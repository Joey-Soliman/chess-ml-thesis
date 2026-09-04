"""Unit tests for game-level PGN eligibility and audit reporting.

All games are constructed in memory. The tests never open the 198 GB source
database, so they remain fast enough to run after every code change.
"""

import json

import chess
import chess.pgn
import pytest

from filter_pgn import (
    GameFilterConfig,
    classify_speed,
    filter_games,
    game_fingerprint,
    rejection_reason,
)


# Twenty legal ply provide a known game that passes the default length rule.
OPENING_MOVES = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
    "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8",
    "h2h3", "c6b8", "d2d4", "b8d7",
]


def make_game(
    moves=OPENING_MOVES,
    *,
    event="Rated Blitz game",
    white_elo="2200",
    black_elo="2150",
    result="1-0",
    white_title="",
    black_title="",
) -> chess.pgn.Game:
    """Build a small legal game with realistic Lichess-style headers."""

    game = chess.pgn.Game()
    game.headers.update({
        "Event": event,
        "Site": "https://lichess.org/testgame",
        "Date": "2026.02.01",
        "Round": "-",
        "White": "TestWhite",
        "Black": "TestBlack",
        "WhiteElo": white_elo,
        "BlackElo": black_elo,
        "Result": result,
        "Variant": "Standard",
        "TimeControl": "180+2",
    })
    if white_title:
        game.headers["WhiteTitle"] = white_title
    if black_title:
        game.headers["BlackTitle"] = black_title

    board = game.board()
    node = game
    for move_uci in moves:
        move = chess.Move.from_uci(move_uci)
        assert move in board.legal_moves  # Protect the test fixture itself.
        node = node.add_variation(move)
        board.push(move)
    return game


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ("Rated UltraBullet game", "ultrabullet"),
        ("Rated Bullet game", "bullet"),
        ("Rated Blitz game", "blitz"),
        ("Rated Rapid game", "rapid"),
        ("Rated Classical game", "classical"),
        ("Rated Correspondence game", "correspondence"),
    ],
)
def test_speed_category_is_read_from_event_header(event, expected):
    game = make_game(event=event)
    assert classify_speed(game.headers) == expected


@pytest.mark.parametrize(
    ("time_control", "expected"),
    [
        ("15+0", "ultrabullet"),
        ("60+1", "bullet"),
        ("180+2", "blitz"),
        ("600+5", "rapid"),
        ("1800+0", "classical"),
        ("?", "unknown"),
    ],
)
def test_speed_falls_back_to_time_control(time_control, expected):
    game = make_game(event="Unclassified game")
    game.headers["TimeControl"] = time_control
    assert classify_speed(game.headers) == expected


def test_default_config_accepts_eligible_game():
    assert rejection_reason(make_game(), GameFilterConfig()) is None


@pytest.mark.parametrize(
    ("game", "expected_reason"),
    [
        (make_game(white_elo="1999"), "rating_below_threshold_or_missing"),
        (make_game(black_elo="?"), "rating_below_threshold_or_missing"),
        (make_game(result="*"), "unfinished_result"),
        (make_game(white_title="BOT"), "bot_player"),
        (make_game(event="Rated Bullet game"), "excluded_speed:bullet"),
        (make_game(moves=OPENING_MOVES[:10]), "game_too_short"),
    ],
)
def test_default_config_rejects_known_quality_problems(game, expected_reason):
    assert rejection_reason(game, GameFilterConfig()) == expected_reason


def test_filter_rules_can_be_disabled_for_controlled_ablations():
    """Configuration changes must be explicit rather than hidden code edits."""

    bot_bullet_game = make_game(event="Rated Bullet game", white_title="BOT")
    config = GameFilterConfig(allowed_speeds=None, exclude_bots=False)
    assert rejection_reason(bot_bullet_game, config) is None


def test_fingerprint_ignores_non_chess_header_differences():
    """The same trajectory remains a duplicate when player metadata changes."""

    first = make_game()
    second = make_game()
    second.headers["White"] = "DifferentName"
    second.headers["Site"] = "https://lichess.org/different"

    assert game_fingerprint(first) == game_fingerprint(second)


def test_filter_writes_one_copy_and_an_auditable_summary(tmp_path):
    """Integration check for output PGN, deduplication, and JSON counts."""

    eligible = make_game()
    duplicate = make_game()
    duplicate.headers["Site"] = "https://lichess.org/duplicate-export"
    bot_game = make_game(white_title="BOT")

    source_path = tmp_path / "input.pgn"
    output_path = tmp_path / "filtered.pgn"
    summary_path = tmp_path / "summary.json"
    def export_game(game):
        # A python-chess exporter is a stateful visitor, so each game needs a
        # fresh instance. Reusing one would concatenate previously visited data.
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
        return game.accept(exporter)

    source_path.write_text(
        "\n\n".join(export_game(game) for game in (eligible, duplicate, bot_game)) + "\n\n",
        encoding="utf-8",
    )

    stats = filter_games(
        input_pgn=str(source_path),
        output_pgn=str(output_path),
        config=GameFilterConfig(),
        summary_path=str(summary_path),
    )

    assert stats.games_seen == 3
    assert stats.games_accepted == 1
    assert stats.duplicate_games == 1
    assert stats.rejection_reasons["duplicate_game"] == 1
    assert stats.rejection_reasons["bot_player"] == 1

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["filter_config"]["min_elo"] == 2000
    assert summary["statistics"]["games_accepted"] == 1
    assert summary["statistics"]["accepted_speeds"] == {"blitz": 1}

    # Finally, confirm the written PGN contains exactly one readable game.
    with output_path.open("r", encoding="utf-8") as stream:
        assert chess.pgn.read_game(stream) is not None
        assert chess.pgn.read_game(stream) is None
