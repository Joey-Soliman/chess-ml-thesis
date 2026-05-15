# src/rl_environment.py

import csv
import json
import random
import chess
import torch

from board_encoder import board_to_tensor


class OneMovePuzzleEnv:
    def __init__(
        self,
        puzzle_csv="data/puzzles/one_move_tactics.csv",
        use_reward_shaping=False,
    ):
        self.puzzles = []
        self.current = None
        self.use_reward_shaping = use_reward_shaping

        with open("data/processed/move_to_idx.json", "r") as f:
            self.move_to_idx = json.load(f)

        with open("data/processed/idx_to_move.json", "r") as f:
            self.idx_to_move = json.load(f)

        with open(puzzle_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                solution_move = row["solution_move"]

                if solution_move in self.move_to_idx:
                    self.puzzles.append(row)

        if len(self.puzzles) == 0:
            raise ValueError("No usable puzzles found.")

        print(f"Loaded {len(self.puzzles)} usable puzzles.")

    def reset(self):
        self.current = random.choice(self.puzzles)

        board = chess.Board(self.current["fen"])
        tensor = board_to_tensor(board)

        legal_action_indices = self.get_legal_action_indices(board)

        return (
            torch.tensor(tensor, dtype=torch.float32),
            board.fen(),
            legal_action_indices,
        )

    def get_legal_action_indices(self, board):
        legal_indices = []

        for move in board.legal_moves:
            move_uci = move.uci()

            if move_uci in self.move_to_idx:
                legal_indices.append(self.move_to_idx[move_uci])

        return legal_indices

    def compute_reward(self, board, move, correct):
        if correct:
            return 1.0

        if move not in board.legal_moves:
            return -1.0

        # Baseline wrong legal move penalty
        reward = -0.1

        if self.use_reward_shaping:
            # Tactical-looking wrong moves are still wrong,
            # but are penalized slightly less.
            if board.is_capture(move):
                reward += 0.03

            board_copy = board.copy()
            board_copy.push(move)

            if board_copy.is_check():
                reward += 0.03

        return reward

    def step(self, action_idx):
        fen = self.current["fen"]
        board = chess.Board(fen)

        move_uci = self.idx_to_move[str(action_idx)]
        solution_move = self.current["solution_move"]

        move = chess.Move.from_uci(move_uci)

        legal = move in board.legal_moves
        correct = move_uci == solution_move

        reward = self.compute_reward(board, move, correct)

        return None, reward, True, {
            "legal": legal,
            "correct": correct,
            "chosen_move": move_uci,
            "solution_move": solution_move,
            "is_capture": legal and board.is_capture(move),
            "is_check": legal and chess.Board(fen).copy(stack=False).variation_san([move]).endswith("+"),
        }