"""Audit neural-state completeness and move-vocabulary coverage.

This module is intentionally read-only with respect to the training pipeline.
It replays the frozen supervised and puzzle splits and answers two validity
questions raised during thesis review:

1. Can the shared 4,208-class vocabulary represent every target and every
   legal action encountered in the study data?
2. How often does the 13-plane neural observation omit relevant castling or
   en-passant state that is still retained by the full FEN/chess environment?

The audit never changes a model, split, checkpoint, or source dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

import chess
import chess.pgn

from dataset import load_move_vocab


# This is the frozen split named in the selected supervised run configuration.
DEFAULT_GAME_SPLIT = Path(
    "data/splits/supervised_exclude_bullet_coordinated_seed42"
)
DEFAULT_PUZZLE_SPLIT = Path("data/puzzles")
DEFAULT_OUTPUT = Path("results/summaries/state_vocabulary_audit.json")


@dataclass(frozen=True)
class PositionRecord:
    """One pre-action state and its expected target move."""

    source: str
    board: chess.Board
    target: chess.Move


def iter_game_positions(path: Path, split_name: str) -> Iterator[PositionRecord]:
    """Yield every supervised pre-move position in a PGN split."""

    with path.open("r", encoding="utf-8", errors="ignore") as stream:
        game_number = 0
        while (game := chess.pgn.read_game(stream)) is not None:
            game_number += 1
            board = game.board()
            for ply_number, move in enumerate(game.mainline_moves(), start=1):
                yield PositionRecord(
                    source=f"games/{split_name}/game-{game_number}/ply-{ply_number}",
                    board=board.copy(stack=False),
                    target=move,
                )
                board.push(move)


def iter_puzzle_positions(path: Path, split_name: str) -> Iterator[PositionRecord]:
    """Yield every learner decision in each prepared multi-step puzzle.

    Prepared puzzle rows begin at the first learner decision.  Moves then
    alternate between the learner (even indices) and the recorded opponent
    reply (odd indices), matching ``MultiStepPuzzleEnv``.
    """

    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            board = chess.Board(row["fen"])
            moves = [chess.Move.from_uci(value) for value in row["solution_moves"].split()]
            for move_index, move in enumerate(moves):
                if move not in board.legal_moves:
                    raise ValueError(
                        f"Illegal puzzle move {move.uci()} in {row['puzzle_id']} "
                        f"at solution index {move_index}"
                    )
                if move_index % 2 == 0:
                    yield PositionRecord(
                        source=(
                            f"puzzles/{split_name}/{row['puzzle_id']}"
                            f"/decision-{move_index // 2 + 1}"
                        ),
                        board=board.copy(stack=False),
                        target=move,
                    )
                board.push(move)


def observation_key(board: chess.Board) -> tuple[str, bool]:
    """Return exactly the information encoded by the current 13 planes.

    Piece placement is the first FEN field.  The second tuple member is the
    side to move. Castling rights, en-passant square, and move clocks are not
    present in the neural observation.
    """

    return board.board_fen(), board.turn


def omitted_state_key(board: chess.Board) -> tuple[str, str]:
    """Return omitted rule state that can affect legal actions."""

    castling = board.castling_xfen() or "-"
    en_passant = chess.square_name(board.ep_square) if board.ep_square is not None else "-"
    return castling, en_passant


def classify_target(board: chess.Board, move: chess.Move) -> str:
    if move.promotion:
        return f"promotion_{chess.piece_name(move.promotion)}"
    if board.is_castling(move):
        return "castling"
    if board.is_en_passant(move):
        return "en_passant"
    return "ordinary"


def audit_records(
    records: Iterable[PositionRecord], move_to_idx: dict[str, int]
) -> dict[str, object]:
    """Summarize coverage and omitted-state incidence for a record stream."""

    counters: Counter[str] = Counter()
    target_types: Counter[str] = Counter()
    missing_targets: list[dict[str, str]] = []
    missing_legal_examples: list[dict[str, object]] = []

    # A collision is meaningful only if the same encoded observation occurs
    # with distinct omitted rule states. We retain legal-move sets to determine
    # whether that hidden difference changes the actions available to a model.
    observations: dict[
        tuple[str, bool], dict[tuple[str, str], set[str]]
    ] = defaultdict(dict)

    for record in records:
        board = record.board
        counters["positions"] += 1
        target_types[classify_target(board, record.target)] += 1

        target_uci = record.target.uci()
        if target_uci not in move_to_idx:
            counters["missing_targets"] += 1
            if len(missing_targets) < 10:
                missing_targets.append({"source": record.source, "move": target_uci})

        legal_moves = {move.uci() for move in board.legal_moves}
        missing_legal = sorted(legal_moves.difference(move_to_idx))
        counters["legal_move_instances"] += len(legal_moves)
        counters["missing_legal_move_instances"] += len(missing_legal)
        if missing_legal and len(missing_legal_examples) < 10:
            missing_legal_examples.append(
                {"source": record.source, "moves": missing_legal}
            )

        if board.has_castling_rights(chess.WHITE) or board.has_castling_rights(chess.BLACK):
            counters["positions_with_castling_rights"] += 1
        if any(board.is_castling(move) for move in board.legal_moves):
            counters["positions_with_legal_castling"] += 1
        if board.ep_square is not None:
            counters["positions_with_ep_square"] += 1
        if board.has_legal_en_passant():
            counters["positions_with_legal_en_passant"] += 1

        observations[observation_key(board)][omitted_state_key(board)] = legal_moves

    ambiguous_observations = 0
    action_changing_observations = 0
    affected_positions = 0
    collision_examples: list[dict[str, object]] = []
    for key, hidden_variants in observations.items():
        if len(hidden_variants) <= 1:
            continue
        ambiguous_observations += 1
        legal_variants = {tuple(sorted(moves)) for moves in hidden_variants.values()}
        changes_actions = len(legal_variants) > 1
        action_changing_observations += int(changes_actions)
        # This is the number of distinct hidden-state variants involved in
        # action-changing collisions, not the number of dataset rows.
        if changes_actions:
            affected_positions += len(hidden_variants)
        if changes_actions and len(collision_examples) < 10:
            collision_examples.append(
                {
                    "board_fen": key[0],
                    "turn": "white" if key[1] else "black",
                    "hidden_variants": [
                        {
                            "castling": hidden[0],
                            "en_passant": hidden[1],
                            "legal_move_count": len(moves),
                        }
                        for hidden, moves in sorted(hidden_variants.items())
                    ],
                }
            )

    total_positions = counters["positions"]
    return {
        "counts": dict(counters),
        "target_move_types": dict(target_types),
        "rates": {
            "target_vocabulary_coverage": (
                1.0 - counters["missing_targets"] / total_positions
                if total_positions
                else None
            ),
            "legal_move_vocabulary_coverage": (
                1.0
                - counters["missing_legal_move_instances"]
                / counters["legal_move_instances"]
                if counters["legal_move_instances"]
                else None
            ),
            "positions_with_castling_rights": (
                counters["positions_with_castling_rights"] / total_positions
                if total_positions
                else None
            ),
            "positions_with_legal_castling": (
                counters["positions_with_legal_castling"] / total_positions
                if total_positions
                else None
            ),
            "positions_with_ep_square": (
                counters["positions_with_ep_square"] / total_positions
                if total_positions
                else None
            ),
            "positions_with_legal_en_passant": (
                counters["positions_with_legal_en_passant"] / total_positions
                if total_positions
                else None
            ),
        },
        "observation_collisions": {
            "unique_encoded_observations": len(observations),
            "observations_with_multiple_hidden_states": ambiguous_observations,
            "observations_where_hidden_state_changes_legal_actions": (
                action_changing_observations
            ),
            "distinct_hidden_variants_in_action_changing_analysis": affected_positions,
            "examples": collision_examples,
        },
        "missing_target_examples": missing_targets,
        "missing_legal_move_examples": missing_legal_examples,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-split-dir", type=Path, default=DEFAULT_GAME_SPLIT)
    parser.add_argument("--puzzle-split-dir", type=Path, default=DEFAULT_PUZZLE_SPLIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    move_to_idx = load_move_vocab()
    sections: dict[str, object] = {
        "audit_scope": {
            "vocabulary_size": len(move_to_idx),
            "neural_observation": "12 piece planes plus side-to-move",
            "omitted_rule_state": ["castling rights", "en-passant square"],
        }
    }

    for split_name in ("train", "validation", "test"):
        game_path = arguments.game_split_dir / (
            "validation.pgn" if split_name == "validation" else f"{split_name}.pgn"
        )
        sections[f"games_{split_name}"] = audit_records(
            iter_game_positions(game_path, split_name), move_to_idx
        )

        puzzle_path = arguments.puzzle_split_dir / (
            "val_puzzles.csv" if split_name == "validation" else f"{split_name}_puzzles.csv"
        )
        sections[f"puzzles_{split_name}"] = audit_records(
            iter_puzzle_positions(puzzle_path, split_name), move_to_idx
        )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(sections, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Saved audit to {arguments.output}")


if __name__ == "__main__":
    main()
