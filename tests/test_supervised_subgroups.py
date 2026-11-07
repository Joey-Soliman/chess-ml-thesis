"""Tests for declared supervised subgroup rules."""

import chess

from analyze_supervised_test import game_phase, move_type, rating_group


def test_rating_group_boundaries():
    assert rating_group(2000, 2000) == "2000-2199"
    assert rating_group(2100, 2300) == "2200-2399"
    assert rating_group(2400, 2400) == "2400+"


def test_opening_phase_has_priority_for_first_twenty_plies():
    assert game_phase(chess.Board(), 19) == "opening (plies 1-20)"


def test_move_type_recognizes_castling_and_capture():
    castle_board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert move_type(castle_board, chess.Move.from_uci("e1g1")) == "castling"

    capture_board = chess.Board("7k/8/8/8/8/8/1p6/KR6 w - - 0 1")
    assert move_type(capture_board, chess.Move.from_uci("b1b2")) == "capture"
