"""Tests for deterministic, game-level train/validation/test splitting."""

import csv
import json

import chess
import chess.pgn
import pytest

from split_games import (
    GameRecord,
    GameSplitConfig,
    assign_splits,
    assign_splits_with_reference,
    assert_disjoint_splits,
    calculate_split_sizes,
    deterministic_sort_key,
    split_games,
)


def make_record(identifier: str, seed: int = 42) -> GameRecord:
    """Create a metadata-only record for fast split-allocation tests."""

    return GameRecord(
        game=None,  # The allocation functions do not inspect the PGN object.
        fingerprint=identifier,
        moves=[],
        source_order=int(identifier),
        sort_key=deterministic_sort_key(identifier, seed),
    )


def make_unique_game(index: int) -> chess.pgn.Game:
    """Create a legal game whose first move makes its trajectory unique."""

    first_moves = ["e2e4", "d2d4", "c2c4", "g1f3", "b1c3"]
    game = chess.pgn.Game()
    game.headers.update({
        "Event": "Rated Blitz game",
        "Site": f"https://lichess.org/test{index}",
        "Date": "2026.02.01",
        "Round": "-",
        "White": f"White{index}",
        "Black": f"Black{index}",
        "WhiteElo": "2200",
        "BlackElo": "2150",
        "Result": "1-0",
        "Variant": "Standard",
        "TimeControl": "180+2",
    })

    board = game.board()
    node = game
    first_move = chess.Move.from_uci(first_moves[index % len(first_moves)])
    node = node.add_variation(first_move)
    board.push(first_move)

    # Add one legal reply selected deterministically from the current board.
    reply = sorted(board.legal_moves, key=lambda move: move.uci())[index % board.legal_moves.count()]
    node.add_variation(reply)
    return game


def export_game(game: chess.pgn.Game) -> str:
    """Use a fresh stateful visitor for every exported PGN."""

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return game.accept(exporter)


def test_ratios_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1.0"):
        GameSplitConfig(train_ratio=0.8, validation_ratio=0.2, test_ratio=0.2).validate()


def test_all_splits_must_have_positive_ratios():
    with pytest.raises(ValueError, match="positive proportion"):
        GameSplitConfig(train_ratio=0.9, validation_ratio=0.1, test_ratio=0.0).validate()


def test_split_sizes_assign_every_game_exactly_once():
    sizes = calculate_split_sizes(101, GameSplitConfig())

    assert sizes == {"train": 80, "validation": 10, "test": 11}
    assert sum(sizes.values()) == 101


def test_assignment_is_disjoint_and_has_exact_counts():
    records = [make_record(str(index)) for index in range(100)]
    assigned = assign_splits(records, GameSplitConfig())

    assert {name: len(values) for name, values in assigned.items()} == {
        "train": 80,
        "validation": 10,
        "test": 10,
    }
    assert_disjoint_splits(assigned)

    all_ids = {
        record.fingerprint
        for split_records in assigned.values()
        for record in split_records
    }
    assert all_ids == {str(index) for index in range(100)}


def test_same_seed_reproduces_exact_membership():
    first_records = [make_record(str(index), seed=42) for index in range(100)]
    second_records = [make_record(str(index), seed=42) for index in reversed(range(100))]

    first = assign_splits(first_records, GameSplitConfig(seed=42))
    second = assign_splits(second_records, GameSplitConfig(seed=42))

    for split_name in ("train", "validation", "test"):
        first_ids = [record.fingerprint for record in first[split_name]]
        second_ids = [record.fingerprint for record in second[split_name]]
        assert first_ids == second_ids


def test_reference_assignment_is_preserved_while_exact_counts_are_filled():
    records = [make_record(str(index)) for index in range(100)]
    reference = {
        "0": "train",
        "1": "validation",
        "2": "test",
        "3": "train",
    }

    assigned = assign_splits_with_reference(records, GameSplitConfig(), reference)

    assert {name: len(values) for name, values in assigned.items()} == {
        "train": 80,
        "validation": 10,
        "test": 10,
    }
    membership = {
        record.fingerprint: split_name
        for split_name, split_records in assigned.items()
        for record in split_records
    }
    assert all(membership[game_id] == split_name for game_id, split_name in reference.items())
    assert_disjoint_splits(assigned)


def test_disjointness_guard_detects_overlap():
    shared = make_record("1")
    overlapping = {"train": [shared], "validation": [shared], "test": []}

    with pytest.raises(AssertionError, match="Train and validation"):
        assert_disjoint_splits(overlapping)


def test_integration_writes_reproducible_split_files_and_manifest(tmp_path):
    """Exercise the public function using small real PGNs."""

    games = [make_unique_game(index) for index in range(10)]
    # Include one exact duplicate to verify it cannot cross a split boundary.
    games.append(games[0])
    input_path = tmp_path / "eligible.pgn"
    input_path.write_text(
        "\n\n".join(export_game(game) for game in games) + "\n\n",
        encoding="utf-8",
    )

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_counts = split_games(str(input_path), str(first_dir), GameSplitConfig(seed=42))
    second_counts = split_games(str(input_path), str(second_dir), GameSplitConfig(seed=42))

    assert first_counts == {"train": 8, "validation": 1, "test": 1}
    assert second_counts == first_counts

    with (first_dir / "split_manifest.csv").open("r", encoding="utf-8") as stream:
        first_manifest = list(csv.DictReader(stream))
    with (second_dir / "split_manifest.csv").open("r", encoding="utf-8") as stream:
        second_manifest = list(csv.DictReader(stream))

    assert first_manifest == second_manifest
    assert len(first_manifest) == 10
    assert len({row["game_id"] for row in first_manifest}) == 10
    assert {row["split"] for row in first_manifest} == {"train", "validation", "test"}

    summary = json.loads((first_dir / "split_summary.json").read_text(encoding="utf-8"))
    assert summary["counts"] == first_counts
    assert summary["total_unique_games"] == 10
    assert summary["duplicates_skipped"] == 1

    # Confirm each output is a readable PGN with the expected number of games.
    for split_name, expected_count in first_counts.items():
        count = 0
        with (first_dir / f"{split_name}.pgn").open("r", encoding="utf-8") as stream:
            while chess.pgn.read_game(stream) is not None:
                count += 1
        assert count == expected_count
