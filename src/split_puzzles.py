"""Create reproducible train, validation, and test puzzle splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


DEFAULT_INPUT_PATH = Path("data/puzzles/prepared_puzzles.csv")
DEFAULT_OUTPUT_DIR = Path("data/puzzles")
DEFAULT_SEED = 42
DEFAULT_TRAIN_RATIO = 0.80
DEFAULT_VAL_RATIO = 0.10


def puzzle_identity(row: dict[str, str]) -> str:
    """Return a stable identity used for deduplication and assignment."""

    puzzle_id = row.get("puzzle_id", "").strip()
    if puzzle_id:
        return puzzle_id

    # PuzzleId should exist in official data, but this deterministic fallback
    # also supports small hand-authored fixtures and legacy prepared files.
    return "|".join(
        [
            row.get("source_fen", row.get("fen", "")).strip(),
            row.get("setup_move", "").strip(),
            row.get("solution_moves", row.get("solution_move", "")).strip(),
        ]
    )


def split_sort_key(identity: str, seed: int) -> str:
    """Create a seeded, stable pseudo-random ordering for one puzzle."""

    return hashlib.sha256(f"{seed}:{identity}".encode("utf-8")).hexdigest()


def deduplicate_rows(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], int]:
    """Keep one row per puzzle identity and report how many were removed."""

    unique_rows: dict[str, dict[str, str]] = {}
    for row in rows:
        identity = puzzle_identity(row)
        if identity not in unique_rows:
            unique_rows[identity] = row

    duplicate_count = len(rows) - len(unique_rows)
    return list(unique_rows.values()), duplicate_count


def partition_rows(
    rows: list[dict[str, str]],
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> dict[str, list[dict[str, str]]]:
    """Assign deduplicated rows to exact-size deterministic data splits."""

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between zero and one")
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between zero and one")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must leave room for test data")

    ordered_rows = sorted(
        rows,
        key=lambda row: split_sort_key(puzzle_identity(row), seed),
    )

    train_end = int(len(ordered_rows) * train_ratio)
    val_end = train_end + int(len(ordered_rows) * val_ratio)

    return {
        "train": ordered_rows[:train_end],
        "val": ordered_rows[train_end:val_end],
        "test": ordered_rows[val_end:],
    }


def write_csv(
    path: Path,
    rows: list[dict[str, str]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_puzzles(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = DEFAULT_SEED,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
) -> dict[str, int | float | str]:
    """Read prepared puzzles, deduplicate them, and write all three splits."""

    if not input_path.is_file():
        raise FileNotFoundError(f"Prepared puzzle file not found: {input_path}")

    with input_path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if not reader.fieldnames:
            raise ValueError(f"Puzzle file has no CSV header: {input_path}")
        fieldnames = list(reader.fieldnames)
        input_rows = list(reader)

    unique_rows, duplicates_removed = deduplicate_rows(input_rows)
    splits = partition_rows(
        unique_rows,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {
        name: output_dir / f"{name}_puzzles.csv" for name in splits
    }
    for name, rows in splits.items():
        write_csv(split_paths[name], rows, fieldnames)

    manifest: dict[str, int | float | str] = {
        "input_path": str(input_path),
        "seed": seed,
        "train_ratio": train_ratio,
        "validation_ratio": val_ratio,
        # Avoid an unhelpful value such as 0.09999999999999995 in the
        # human-readable experiment manifest.
        "test_ratio": round(1.0 - train_ratio - val_ratio, 10),
        "input_rows": len(input_rows),
        "duplicates_removed": duplicates_removed,
        "unique_rows": len(unique_rows),
        "train_rows": len(splits["train"]),
        "validation_rows": len(splits["val"]),
        "test_rows": len(splits["test"]),
        "train_path": str(split_paths["train"]),
        "validation_path": str(split_paths["val"]),
        "test_path": str(split_paths["test"]),
    }

    manifest_path = output_dir / "puzzle_split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
        manifest_file.write("\n")

    print(
        f"Split {len(unique_rows)} unique puzzles into "
        f"{len(splits['train'])} train, {len(splits['val'])} validation, "
        f"and {len(splits['test'])} test rows."
    )
    print(f"Removed {duplicates_removed} duplicate rows.")
    print(f"Saved split manifest to {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create deterministic train/validation/test puzzle splits."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_RATIO)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    split_puzzles(
        input_path=arguments.input,
        output_dir=arguments.output_dir,
        seed=arguments.seed,
        train_ratio=arguments.train_ratio,
        val_ratio=arguments.val_ratio,
    )
