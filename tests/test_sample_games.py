"""Tests for deterministic representative sampling of very large PGNs."""

import csv
import json
import random

import chess
import chess.pgn
import pytest

from sample_games import (
    SPEED_POLICIES,
    SampledGame,
    SamplingConfig,
    align_to_next_game,
    build_filter_config,
    consider_candidate,
    sample_games,
    selected_records,
    selection_key,
    window_offsets,
)


def make_game(index: int, speed: str = "Blitz") -> chess.pgn.Game:
    """Generate a deterministic legal 20-ply trajectory for one test game."""

    game = chess.pgn.Game()
    game.headers.update({
        "Event": f"Rated {speed} game",
        "Site": f"https://lichess.org/sample{index}",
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

    rng = random.Random(index)
    board = game.board()
    node = game
    for _ in range(20):
        legal_moves = sorted(board.legal_moves, key=lambda move: move.uci())
        move = legal_moves[rng.randrange(len(legal_moves))]
        node = node.add_variation(move)
        board.push(move)
        if board.is_game_over():
            break

    # Extremely short random games would fail the filter and make this fixture
    # unsuitable. The deterministic seeds used here all reach 20 ply.
    assert node.ply() == 20
    return game


def export_game(game: chess.pgn.Game) -> str:
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return game.accept(exporter)


def dummy_candidate(identifier: str, key: int) -> SampledGame:
    return SampledGame(
        game=None,
        fingerprint=identifier,
        selection_key=key,
        window_index=0,
        byte_offset=0,
        order_within_window=0,
        plies=20,
    )


def test_named_speed_policies_differ_only_by_bullet():
    assert SPEED_POLICIES["include_bullet"] == ("bullet", "blitz", "rapid", "classical")
    assert SPEED_POLICIES["exclude_bullet"] == ("blitz", "rapid", "classical")


def test_speed_policy_becomes_explicit_filter_configuration():
    include = build_filter_config("include_bullet")
    exclude = build_filter_config("exclude_bullet")

    assert "bullet" in include.allowed_speeds
    assert "bullet" not in exclude.allowed_speeds
    assert include.min_elo == exclude.min_elo == 2000


def test_sampling_config_rejects_unknown_policy():
    with pytest.raises(ValueError, match="Unknown speed_policy"):
        SamplingConfig(speed_policy="all_games").validate()


def test_window_offsets_use_even_region_boundaries():
    assert window_offsets(file_size=1000, num_windows=4) == [0, 250, 500, 750]


def test_alignment_skips_partial_game_and_finds_next_event(tmp_path):
    content = b"partial move text\nmore text\n[Event \"Game\"]\n[Result \"1-0\"]\n\n1. e4 1-0\n"
    path = tmp_path / "alignment.pgn"
    path.write_bytes(content)

    with path.open("rb") as stream:
        aligned = align_to_next_game(stream, approximate_offset=3)
        assert aligned == content.index(b"[Event")
        assert stream.readline().startswith(b"[Event ")


def test_selection_key_is_reproducible_and_seeded():
    assert selection_key("game-a", 42) == selection_key("game-a", 42)
    assert selection_key("game-a", 42) != selection_key("game-a", 7)


def test_bottom_k_keeps_only_smallest_selection_keys():
    heap = []
    selected_ids = set()
    for key in (50, 10, 40, 20, 30):
        consider_candidate(heap, selected_ids, dummy_candidate(str(key), key), target_games=3)

    assert [record.selection_key for record in selected_records(heap)] == [10, 20, 30]
    assert selected_ids == {"10", "20", "30"}


def test_bottom_k_rejects_duplicate_retained_trajectory():
    heap = []
    selected_ids = set()
    candidate = dummy_candidate("same-game", 10)

    assert consider_candidate(heap, selected_ids, candidate, target_games=3)
    assert not consider_candidate(heap, selected_ids, candidate, target_games=3)
    assert len(heap) == 1


def test_sampler_writes_reproducible_outputs_from_multiple_windows(tmp_path):
    """Run the public sampler twice and compare selected game IDs."""

    games = [make_game(index) for index in range(12)]
    input_path = tmp_path / "raw.pgn"
    input_path.write_text(
        "\n\n".join(export_game(game) for game in games) + "\n\n",
        encoding="utf-8",
    )

    config = SamplingConfig(
        target_games=5,
        num_windows=3,
        games_per_window=6,
        seed=42,
        speed_policy="include_bullet",
    )
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_stats = sample_games(str(input_path), str(first_dir), config)
    second_stats = sample_games(str(input_path), str(second_dir), config)

    assert first_stats.selected_games == second_stats.selected_games == 5
    assert first_stats.games_scanned > 0
    assert first_stats.eligible_candidates >= 5

    with (first_dir / "sampling_manifest.csv").open("r", encoding="utf-8") as stream:
        first_manifest = list(csv.DictReader(stream))
    with (second_dir / "sampling_manifest.csv").open("r", encoding="utf-8") as stream:
        second_manifest = list(csv.DictReader(stream))

    assert first_manifest == second_manifest
    assert len(first_manifest) == 5
    assert len({row["game_id"] for row in first_manifest}) == 5
    assert {int(row["window_index"]) for row in first_manifest}.issubset({0, 1, 2})

    summary = json.loads((first_dir / "sampling_summary.json").read_text(encoding="utf-8"))
    assert summary["sampling_config"]["speed_policy"] == "include_bullet"
    assert summary["speed_policy_moves"] == ["bullet", "blitz", "rapid", "classical"]
    assert summary["statistics"]["selected_games"] == 5

    # The selected PGN must contain exactly the requested number of games.
    parsed_count = 0
    with (first_dir / "sampled_games.pgn").open("r", encoding="utf-8") as stream:
        while chess.pgn.read_game(stream) is not None:
            parsed_count += 1
    assert parsed_count == 5


def test_sampler_can_allow_documented_shortfall(tmp_path):
    input_path = tmp_path / "small.pgn"
    input_path.write_text(export_game(make_game(1)) + "\n\n", encoding="utf-8")
    output_dir = tmp_path / "output"
    config = SamplingConfig(
        target_games=5,
        num_windows=1,
        games_per_window=2,
        require_full_target=False,
    )

    stats = sample_games(str(input_path), str(output_dir), config)
    assert stats.selected_games == 1
