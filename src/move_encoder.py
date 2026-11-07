"""Build the shared, data-independent UCI move action vocabulary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess


DEFAULT_OUTPUT_DIR = Path("data/processed")
PROMOTION_PIECES = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)


def build_complete_move_vocab() -> tuple[dict[str, int], dict[int, str]]:
    """Return a deterministic vocabulary covering every standard-chess move.

    Ordinary moves are represented by every distinct from/to square pair.
    This deliberately includes geometrically impossible pairs; legal-action
    masking removes them for each board. Promotions require separate UCI labels
    for queen, rook, bishop, and knight choices and are added explicitly.

    Because this vocabulary does not depend on training data, a move appearing
    only in validation, test, or puzzle data can never become an unknown class.
    """

    moves = {
        chess.Move(from_square, to_square).uci()
        for from_square in chess.SQUARES
        for to_square in chess.SQUARES
        if from_square != to_square
    }

    # White promotes from rank 7 to rank 8; Black promotes from rank 2 to rank
    # 1. A pawn may move straight or capture one file left/right.
    for from_rank, to_rank in ((6, 7), (1, 0)):
        for from_file in range(8):
            from_square = chess.square(from_file, from_rank)
            for file_delta in (-1, 0, 1):
                to_file = from_file + file_delta
                if not 0 <= to_file < 8:
                    continue
                to_square = chess.square(to_file, to_rank)
                for promotion_piece in PROMOTION_PIECES:
                    moves.add(
                        chess.Move(
                            from_square,
                            to_square,
                            promotion=promotion_piece,
                        ).uci()
                    )

    move_list = sorted(moves)
    move_to_idx = {move: index for index, move in enumerate(move_list)}
    idx_to_move = {index: move for move, index in move_to_idx.items()}
    return move_to_idx, idx_to_move


def save_vocab(
    move_to_idx: dict[str, int],
    idx_to_move: dict[int, str],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "move_to_idx.json").open("w", encoding="utf-8") as stream:
        json.dump(move_to_idx, stream, sort_keys=True)
        stream.write("\n")
    with (output_dir / "idx_to_move.json").open("w", encoding="utf-8") as stream:
        json.dump(idx_to_move, stream, sort_keys=True)
        stream.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    move_to_idx, idx_to_move = build_complete_move_vocab()
    save_vocab(move_to_idx, idx_to_move, output_dir=arguments.output_dir)
    print(f"Saved {len(move_to_idx)} move classes to {arguments.output_dir}")
