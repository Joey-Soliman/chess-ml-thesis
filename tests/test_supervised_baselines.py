"""Tests for transparent supervised baselines."""

from collections import Counter

import chess

from evaluate_supervised_baselines import rank_legal_moves


def test_frequency_baseline_masks_illegal_globally_frequent_move():
    board = chess.Board()
    counts = Counter({"e7e5": 1000, "e2e4": 10, "d2d4": 5})

    ranked = rank_legal_moves(board, counts)

    assert "e7e5" not in ranked
    assert ranked[0] == "e2e4"


def test_frequency_ties_are_deterministic():
    board = chess.Board()
    ranked = rank_legal_moves(board, Counter())

    assert ranked == sorted(move.uci() for move in board.legal_moves)
