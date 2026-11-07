"""Create deterministic, game-disjoint train/validation/test PGN files.

Splitting complete games before generating move samples prevents positions from
one game appearing in more than one dataset. This module expects an already
eligible PGN produced by ``filter_pgn.py`` and writes:

    <output_dir>/train.pgn
    <output_dir>/validation.pgn
    <output_dir>/test.pgn
    <output_dir>/split_manifest.csv
    <output_dir>/split_summary.json

The manifest is the permanent record of which game belongs to each split.
Future dataset builds should consume these PGNs rather than split tensors.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Optional

import chess.pgn

from filter_pgn import classify_speed, game_fingerprint, mainline_uci_moves, safe_int


@dataclass(frozen=True)
class GameSplitConfig:
    """Configuration for a reproducible split of complete games."""

    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42

    def validate(self) -> None:
        """Reject invalid proportions before creating any output files."""

        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(ratio < 0 for ratio in ratios):
            raise ValueError("Split ratios cannot be negative.")
        if not abs(sum(ratios) - 1.0) < 1e-9:
            raise ValueError("Train, validation, and test ratios must sum to 1.0.")
        if self.train_ratio == 0 or self.validation_ratio == 0 or self.test_ratio == 0:
            raise ValueError("All three splits must contain a positive proportion.")


@dataclass
class GameRecord:
    """One parsed game plus the metadata needed for a split manifest."""

    game: chess.pgn.Game
    fingerprint: str
    moves: list[str]
    source_order: int
    sort_key: str


def deterministic_sort_key(fingerprint: str, seed: int) -> str:
    """Return a stable pseudo-random ordering key for a game.

    Sorting hashes gives the same shuffled order on every operating system and
    Python version. It also avoids relying on the source PGN's chronological
    ordering. The seed is included so a deliberately different split can be
    generated and documented when required.
    """

    value = f"{seed}:{fingerprint}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def calculate_split_sizes(total_games: int, config: GameSplitConfig) -> dict[str, int]:
    """Calculate exact counts while ensuring all games are assigned once.

    Train and validation counts use floor through ``int``. The test split gets
    the remainder, preventing a game from being lost due to rounding.
    """

    config.validate()
    train_count = int(total_games * config.train_ratio)
    validation_count = int(total_games * config.validation_ratio)
    test_count = total_games - train_count - validation_count
    return {
        "train": train_count,
        "validation": validation_count,
        "test": test_count,
    }


def load_unique_games(input_pgn: Path, seed: int, max_games: Optional[int] = None) -> tuple[list[GameRecord], int]:
    """Read games, reject duplicate trajectories, and compute stable keys.

    ``max_games`` is intended for fast development runs. It selects the first N
    games in the eligible PGN, so final representative sampling must occur when
    the eligible corpus itself is constructed.

    Returns the unique records and the number of duplicates skipped.
    """

    records: list[GameRecord] = []
    fingerprints: set[str] = set()
    duplicate_count = 0

    with input_pgn.open("r", encoding="utf-8", errors="ignore") as stream:
        source_order = 0
        while max_games is None or len(records) < max_games:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            source_order += 1
            moves = mainline_uci_moves(game)
            fingerprint = game_fingerprint(game, moves)

            if fingerprint in fingerprints:
                duplicate_count += 1
                continue
            fingerprints.add(fingerprint)

            records.append(
                GameRecord(
                    game=game,
                    fingerprint=fingerprint,
                    moves=moves,
                    source_order=source_order,
                    sort_key=deterministic_sort_key(fingerprint, seed),
                )
            )

    return records, duplicate_count


def assign_splits(records: list[GameRecord], config: GameSplitConfig) -> dict[str, list[GameRecord]]:
    """Assign each complete game to exactly one split with exact counts."""

    sizes = calculate_split_sizes(len(records), config)
    ordered = sorted(records, key=lambda record: record.sort_key)
    train_end = sizes["train"]
    validation_end = train_end + sizes["validation"]

    return {
        "train": ordered[:train_end],
        "validation": ordered[train_end:validation_end],
        "test": ordered[validation_end:],
    }


def assign_splits_with_reference(
    records: list[GameRecord],
    config: GameSplitConfig,
    reference_assignments: dict[str, str],
) -> dict[str, list[GameRecord]]:
    """Create exact-size splits while preserving known game assignments.

    Dataset-policy ablations can contain many of the same games. Splitting each
    sampled corpus independently can accidentally put a shared game in one
    policy's training set and another policy's validation or test set. This
    function fixes shared games to their reference split, then deterministically
    fills the remaining capacity with games unique to the new corpus.
    """

    valid_names = ("train", "validation", "test")
    invalid_names = set(reference_assignments.values()) - set(valid_names)
    if invalid_names:
        raise ValueError(f"Unknown reference split names: {sorted(invalid_names)}")

    target_sizes = calculate_split_sizes(len(records), config)
    assigned: dict[str, list[GameRecord]] = {name: [] for name in valid_names}
    unassigned: list[GameRecord] = []

    for record in records:
        split_name = reference_assignments.get(record.fingerprint)
        if split_name is None:
            unassigned.append(record)
        else:
            assigned[split_name].append(record)

    for split_name in valid_names:
        if len(assigned[split_name]) > target_sizes[split_name]:
            raise ValueError(
                f"Reference assignments exceed the {split_name} capacity: "
                f"{len(assigned[split_name])} > {target_sizes[split_name]}"
            )

    ordered_unassigned = sorted(unassigned, key=lambda record: record.sort_key)
    cursor = 0
    for split_name in valid_names:
        remaining = target_sizes[split_name] - len(assigned[split_name])
        assigned[split_name].extend(ordered_unassigned[cursor : cursor + remaining])
        cursor += remaining

    if cursor != len(ordered_unassigned):
        raise AssertionError("Not every unassigned game was allocated")

    return assigned


def load_reference_manifest(path: str | Path) -> dict[str, str]:
    """Load the permanent game-to-split mapping from an existing manifest."""

    assignments: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            assignments[row["game_id"]] = row["split"]
    return assignments


def write_split_pgn(path: Path, records: list[GameRecord]) -> None:
    """Write complete games without changing headers, comments, or moves."""

    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            print(record.game, file=stream, end="\n\n")


def manifest_row(record: GameRecord, split_name: str) -> dict[str, object]:
    """Extract analysis metadata without placing it in the model input."""

    headers = record.game.headers
    return {
        "game_id": record.fingerprint,
        "split": split_name,
        "source_order": record.source_order,
        "site": headers.get("Site", ""),
        "date": headers.get("Date", ""),
        "white": headers.get("White", ""),
        "black": headers.get("Black", ""),
        "white_elo": safe_int(headers.get("WhiteElo")),
        "black_elo": safe_int(headers.get("BlackElo")),
        "result": headers.get("Result", ""),
        "speed": classify_speed(headers),
        "time_control": headers.get("TimeControl", ""),
        "plies": len(record.moves),
    }


def write_manifest(path: Path, split_records: dict[str, list[GameRecord]]) -> None:
    """Write one row per game so split membership can be audited later."""

    fieldnames = [
        "game_id",
        "split",
        "source_order",
        "site",
        "date",
        "white",
        "black",
        "white_elo",
        "black_elo",
        "result",
        "speed",
        "time_control",
        "plies",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for split_name in ("train", "validation", "test"):
            for record in split_records[split_name]:
                writer.writerow(manifest_row(record, split_name))


def assert_disjoint_splits(split_records: dict[str, list[GameRecord]]) -> None:
    """Fail immediately if a game appears in more than one split."""

    id_sets = {
        split_name: {record.fingerprint for record in records}
        for split_name, records in split_records.items()
    }
    if not id_sets["train"].isdisjoint(id_sets["validation"]):
        raise AssertionError("Train and validation splits overlap.")
    if not id_sets["train"].isdisjoint(id_sets["test"]):
        raise AssertionError("Train and test splits overlap.")
    if not id_sets["validation"].isdisjoint(id_sets["test"]):
        raise AssertionError("Validation and test splits overlap.")


def split_games(
    input_pgn: str,
    output_dir: str,
    config: GameSplitConfig = GameSplitConfig(),
    max_games: Optional[int] = None,
    reference_manifest: str | None = None,
) -> dict[str, int]:
    """Create split PGNs, manifest, and summary from an eligible corpus."""

    config.validate()
    input_path = Path(input_pgn)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    records, duplicates_skipped = load_unique_games(input_path, config.seed, max_games=max_games)
    if len(records) < 3:
        raise ValueError("At least three unique games are required for train/validation/test splitting.")

    if reference_manifest is None:
        split_records = assign_splits(records, config)
    else:
        split_records = assign_splits_with_reference(
            records,
            config,
            load_reference_manifest(reference_manifest),
        )
    assert_disjoint_splits(split_records)

    for split_name in ("train", "validation", "test"):
        write_split_pgn(destination / f"{split_name}.pgn", split_records[split_name])
    write_manifest(destination / "split_manifest.csv", split_records)

    counts = {name: len(items) for name, items in split_records.items()}
    summary = {
        "input_pgn": str(input_path),
        "output_dir": str(destination),
        "split_config": asdict(config),
        "counts": counts,
        "total_unique_games": len(records),
        "duplicates_skipped": duplicates_skipped,
        "reference_manifest": reference_manifest,
    }
    with (destination / "split_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    print(
        "Game-level split complete.\n"
        f"Train: {counts['train']}\n"
        f"Validation: {counts['validation']}\n"
        f"Test: {counts['test']}\n"
        f"Duplicates skipped: {duplicates_skipped}\n"
        f"Saved to: {destination}"
    )
    return counts


if __name__ == "__main__":
    # This command uses the corrected development corpus. The final corpus will
    # use a separate, frozen directory and manifest after sampling is approved.
    split_games(
        input_pgn="data/filtered/lichess_2026_02_eligible_development.pgn",
        output_dir="data/splits/supervised_development_seed42",
        config=GameSplitConfig(seed=42),
    )
