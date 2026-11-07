"""Prepare a reproducible sample of validated Lichess chess puzzles.

The Lichess puzzle format has an important convention:

* ``FEN`` is the position *before* the opponent's setup move.
* The first move in ``Moves`` is that setup move.
* The second move is the first move the puzzle solver must find.

The preliminary version of this script paired the source FEN with the first
move. That made the target belong to the wrong side. This version applies the
setup move before saving ``fen`` and retains the complete remaining line for
the future multi-step reinforcement-learning environment.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
from pathlib import Path
from typing import Iterator

import chess
import zstandard as zstd


DEFAULT_INPUT_PATH = Path("data/puzzles/lichess_db_puzzle.csv.zst")
DEFAULT_OUTPUT_PATH = Path("data/puzzles/prepared_puzzles.csv")
DEFAULT_MAX_PUZZLES = 25_000
DEFAULT_SEED = 42
PROGRESS_INTERVAL = 500_000

# These columns reproduce the transformation and support both the old one-step
# baseline and the later multi-step reinforcement-learning environment.
OUTPUT_FIELDS = [
    "puzzle_id",
    "source_fen",
    "setup_move",
    "fen",
    "solution_move",
    "solution_moves",
    "solution_plies",
    "rating",
    "rating_deviation",
    "popularity",
    "num_plays",
    "themes",
    "game_url",
    "opening_tags",
]


def iter_puzzle_rows(input_path: Path) -> Iterator[dict[str, str]]:
    """Yield CSV rows without loading the multi-gigabyte archive into memory."""

    with input_path.open("rb") as compressed_file:
        decompressor = zstd.ZstdDecompressor()
        with decompressor.stream_reader(compressed_file) as binary_stream:
            # TextIOWrapper incrementally decodes the decompressed bytes. The
            # earlier implementation called read().splitlines(), which could
            # expand the entire Lichess archive in RAM.
            with io.TextIOWrapper(
                binary_stream,
                encoding="utf-8",
                errors="replace",
                newline="",
            ) as text_stream:
                yield from csv.DictReader(text_stream)


def transform_puzzle(row: dict[str, str]) -> dict[str, str] | None:
    """Validate one Lichess row and convert it to the project schema.

    Returning ``None`` rejects malformed puzzles instead of allowing a bad
    position or illegal move to fail later in a training run.
    """

    source_fen = row.get("FEN", "").strip()
    moves = row.get("Moves", "").split()

    # At least two plies are required: the opponent setup move followed by the
    # first move that the learning agent is expected to choose.
    if not source_fen or len(moves) < 2:
        return None

    try:
        board = chess.Board(source_fen)

        # Validate every move. The multi-step environment will replay the full
        # continuation and needs assurance that it is internally consistent.
        for ply, move_uci in enumerate(moves):
            move = chess.Move.from_uci(move_uci)
            if move not in board.legal_moves:
                return None

            board.push(move)

            # Save the player-facing position after the opponent's setup move.
            if ply == 0:
                player_fen = board.fen()
    except (ValueError, chess.InvalidMoveError):
        return None

    solution_moves = moves[1:]

    return {
        "puzzle_id": row.get("PuzzleId", "").strip(),
        "source_fen": source_fen,
        "setup_move": moves[0],
        "fen": player_fen,
        # Compatibility field for the existing one-move baseline.
        "solution_move": solution_moves[0],
        # All remaining plies for multi-step DQN/Double DQN episodes.
        "solution_moves": " ".join(solution_moves),
        "solution_plies": str(len(solution_moves)),
        "rating": row.get("Rating", "").strip(),
        "rating_deviation": row.get("RatingDeviation", "").strip(),
        "popularity": row.get("Popularity", "").strip(),
        "num_plays": row.get("NbPlays", "").strip(),
        "themes": row.get("Themes", "").strip(),
        "game_url": row.get("GameUrl", "").strip(),
        "opening_tags": row.get("OpeningTags", "").strip(),
    }


def reservoir_sample(
    rows: Iterator[dict[str, str]],
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, str]], int, int]:
    """Uniformly sample valid puzzles while scanning the archive once.

    Reservoir sampling gives every valid puzzle the same chance of selection
    without storing the full database. This avoids the bias from stopping
    after the first N rows.
    """

    rng = random.Random(seed)
    sample: list[dict[str, str]] = []
    scanned_count = 0
    valid_count = 0

    for raw_row in rows:
        scanned_count += 1
        if scanned_count % PROGRESS_INTERVAL == 0:
            print(
                f"Scanned {scanned_count:,} rows; "
                f"found {valid_count:,} valid puzzles...",
                flush=True,
            )

        puzzle = transform_puzzle(raw_row)
        if puzzle is None:
            continue

        valid_count += 1

        if len(sample) < sample_size:
            sample.append(puzzle)
            continue

        # For valid puzzle n, retain it with probability sample_size / n.
        replacement_index = rng.randrange(valid_count)
        if replacement_index < sample_size:
            sample[replacement_index] = puzzle

    return sample, scanned_count, valid_count


def prepare_puzzles(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    max_puzzles: int = DEFAULT_MAX_PUZZLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, int | str]:
    """Create the prepared puzzle CSV and return a small run summary."""

    if max_puzzles <= 0:
        raise ValueError("max_puzzles must be greater than zero")
    if not input_path.is_file():
        raise FileNotFoundError(f"Puzzle archive not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    sample, scanned_count, valid_count = reservoir_sample(
        iter_puzzle_rows(input_path),
        sample_size=max_puzzles,
        seed=seed,
    )

    # Stable ordering makes repeated runs with the same input and seed easier
    # to compare instead of preserving reservoir insertion order.
    sample.sort(key=lambda puzzle: puzzle["puzzle_id"])

    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(sample)

    summary: dict[str, int | str] = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "seed": seed,
        "rows_scanned": scanned_count,
        "valid_rows": valid_count,
        "rows_written": len(sample),
    }

    print(
        "Prepared "
        f"{summary['rows_written']} puzzles from {summary['valid_rows']} valid "
        f"rows ({summary['rows_scanned']} rows scanned)."
    )
    print(f"Saved prepared puzzles to {output_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a reproducible sample from the Lichess puzzle archive."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max-puzzles", type=int, default=DEFAULT_MAX_PUZZLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    prepare_puzzles(
        input_path=arguments.input,
        output_path=arguments.output,
        max_puzzles=arguments.max_puzzles,
        seed=arguments.seed,
    )
