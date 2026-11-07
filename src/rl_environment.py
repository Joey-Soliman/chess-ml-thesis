"""Puzzle environments for one-step and multi-step RL experiments.

The multi-step environment exposes only positions where the learning agent is
to move. After a correct agent move, it automatically plays the opponent reply
recorded in the Lichess solution and returns the next decision state.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import chess
import torch

from board_encoder import board_to_tensor


class MultiStepPuzzleEnv:
    """A deterministic-line chess puzzle environment for value-based RL.

    A wrong action terminates the episode because the supplied Lichess line no
    longer defines an opponent response. A correct action advances the board,
    applies the recorded opponent reply, and exposes the next solver decision.
    """

    def __init__(
        self,
        puzzle_csv: str | Path = "data/puzzles/train_puzzles.csv",
        move_to_idx_path: str | Path = "data/processed/move_to_idx.json",
        idx_to_move_path: str | Path = "data/processed/idx_to_move.json",
        *,
        seed: int = 42,
        use_reward_shaping: bool = False,
        correct_step_reward: float = 0.2,
        completion_reward: float = 1.0,
        wrong_legal_reward: float = -0.25,
        illegal_reward: float = -1.0,
        max_agent_moves: int | None = None,
    ) -> None:
        self.puzzle_csv = Path(puzzle_csv)
        self.use_reward_shaping = use_reward_shaping
        self.correct_step_reward = correct_step_reward
        self.completion_reward = completion_reward
        self.wrong_legal_reward = wrong_legal_reward
        self.illegal_reward = illegal_reward
        self.max_agent_moves = max_agent_moves
        self.rng = random.Random(seed)

        with Path(move_to_idx_path).open("r", encoding="utf-8") as move_file:
            self.move_to_idx: dict[str, int] = json.load(move_file)
        with Path(idx_to_move_path).open("r", encoding="utf-8") as move_file:
            self.idx_to_move: dict[str, str] = json.load(move_file)

        self.puzzles: list[dict[str, Any]] = []
        rejected_count = 0

        with self.puzzle_csv.open("r", encoding="utf-8", newline="") as puzzle_file:
            for row in csv.DictReader(puzzle_file):
                puzzle = self._parse_usable_puzzle(row)
                if puzzle is None:
                    rejected_count += 1
                else:
                    self.puzzles.append(puzzle)

        if not self.puzzles:
            raise ValueError(f"No usable puzzles found in {self.puzzle_csv}")

        self.rejected_count = rejected_count
        self.current: dict[str, Any] | None = None
        self.board: chess.Board | None = None
        self.line_index = 0
        self.agent_moves_completed = 0
        self.done = True

    def _parse_usable_puzzle(
        self, row: dict[str, str]
    ) -> dict[str, Any] | None:
        """Validate a prepared row and ensure every agent target is encodable."""

        fen = row.get("fen", "").strip()
        solution_text = row.get("solution_moves", "").strip()

        # Backward compatibility permits old one-move fixture files, although
        # newly prepared data always supplies solution_moves.
        if not solution_text:
            solution_text = row.get("solution_move", "").strip()

        solution_moves = solution_text.split()
        if not fen or not solution_moves:
            return None

        try:
            board = chess.Board(fen)
            for index, move_uci in enumerate(solution_moves):
                move = chess.Move.from_uci(move_uci)
                if move not in board.legal_moves:
                    return None

                # Even offsets are agent decisions. Every such move must map to
                # an output neuron in the shared move vocabulary.
                if index % 2 == 0 and move_uci not in self.move_to_idx:
                    return None
                board.push(move)
        except (ValueError, chess.InvalidMoveError):
            return None

        parsed = dict(row)
        parsed["solution_moves"] = solution_moves
        return parsed

    def _observation(self) -> tuple[torch.Tensor, str, list[int]]:
        if self.board is None:
            raise RuntimeError("reset() must be called before requesting a state")

        tensor = torch.tensor(board_to_tensor(self.board), dtype=torch.float32)
        return tensor, self.board.fen(), self.get_legal_action_indices(self.board)

    def reset(
        self, puzzle_index: int | None = None
    ) -> tuple[torch.Tensor, str, list[int]]:
        """Start a random puzzle, or a specific puzzle for deterministic tests."""

        if puzzle_index is None:
            self.current = self.rng.choice(self.puzzles)
        else:
            self.current = self.puzzles[puzzle_index]

        self.board = chess.Board(self.current["fen"])
        self.line_index = 0
        self.agent_moves_completed = 0
        self.done = False
        return self._observation()

    def get_legal_action_indices(self, board: chess.Board) -> list[int]:
        """Return vocabulary indices for legal moves in the current position."""

        return [
            self.move_to_idx[move.uci()]
            for move in board.legal_moves
            if move.uci() in self.move_to_idx
        ]

    def _wrong_move_reward(self, move: chess.Move, legal: bool) -> float:
        if not legal:
            return self.illegal_reward

        reward = self.wrong_legal_reward
        if not self.use_reward_shaping or self.board is None:
            return reward

        # This preserves the preliminary reward-shaping condition as an
        # explicit experiment. Tactical-looking wrong moves remain negative.
        if self.board.is_capture(move):
            reward += 0.05

        board_after_move = self.board.copy(stack=False)
        board_after_move.push(move)
        if board_after_move.is_check():
            reward += 0.05

        return reward

    def step(
        self, action_idx: int
    ) -> tuple[
        tuple[torch.Tensor, str, list[int]] | None,
        float,
        bool,
        dict[str, Any],
    ]:
        """Apply one agent decision and advance through the scripted reply."""

        if self.current is None or self.board is None:
            raise RuntimeError("reset() must be called before step()")
        if self.done:
            raise RuntimeError("The episode is finished; call reset() before step()")

        solution_moves: list[str] = self.current["solution_moves"]
        expected_move = solution_moves[self.line_index]
        chosen_uci = self.idx_to_move.get(str(action_idx))

        chosen_move: chess.Move | None = None
        if chosen_uci is not None:
            try:
                chosen_move = chess.Move.from_uci(chosen_uci)
            except (ValueError, chess.InvalidMoveError):
                chosen_move = None

        legal = chosen_move is not None and chosen_move in self.board.legal_moves
        correct = legal and chosen_uci == expected_move

        info: dict[str, Any] = {
            "puzzle_id": self.current.get("puzzle_id", ""),
            "legal": legal,
            "correct": correct,
            "chosen_move": chosen_uci,
            "expected_move": expected_move,
            "opponent_move": None,
            "agent_moves_completed": self.agent_moves_completed,
            "solved": False,
        }

        if not correct:
            self.done = True
            reward = (
                self.illegal_reward
                if chosen_move is None
                else self._wrong_move_reward(chosen_move, legal)
            )
            return None, reward, True, info

        self.board.push(chosen_move)
        self.line_index += 1
        self.agent_moves_completed += 1
        info["agent_moves_completed"] = self.agent_moves_completed

        line_complete = self.line_index >= len(solution_moves)
        step_limit_reached = (
            self.max_agent_moves is not None
            and self.agent_moves_completed >= self.max_agent_moves
        )

        if line_complete or step_limit_reached:
            self.done = True
            info["solved"] = line_complete
            info["truncated"] = step_limit_reached and not line_complete
            return None, self.completion_reward, True, info

        # The next move belongs to the puzzle opponent and is deterministic.
        opponent_uci = solution_moves[self.line_index]
        opponent_move = chess.Move.from_uci(opponent_uci)
        self.board.push(opponent_move)
        self.line_index += 1
        info["opponent_move"] = opponent_uci

        # Defensive handling for a line that ends on the opponent's reply.
        if self.line_index >= len(solution_moves):
            self.done = True
            info["solved"] = True
            return None, self.completion_reward, True, info

        return self._observation(), self.correct_step_reward, False, info


class OneMovePuzzleEnv(MultiStepPuzzleEnv):
    """Compatibility baseline that ends after the first correct agent move."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["max_agent_moves"] = 1
        super().__init__(*args, **kwargs)
