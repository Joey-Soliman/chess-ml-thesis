"""Focused tests for the state and action-vocabulary audit."""

from __future__ import annotations

import chess

from audit_state_and_vocabulary import (
    PositionRecord,
    audit_records,
    observation_key,
    omitted_state_key,
)
from move_encoder import build_complete_move_vocab


def test_observation_key_deliberately_omits_castling_and_en_passant():
    board_with_rights = chess.Board()
    board_without_rights = chess.Board(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"
    )

    assert observation_key(board_with_rights) == observation_key(board_without_rights)
    assert omitted_state_key(board_with_rights) != omitted_state_key(board_without_rights)


def test_complete_vocabulary_covers_special_targets_and_all_legal_moves():
    move_to_idx, _ = build_complete_move_vocab()
    positions = [
        # Both sides can castle.
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
        # White can capture en passant on d6.
        ("8/8/8/3pP3/8/8/8/K6k w - d6 0 1", "e5d6"),
        # White underpromotes to a knight.
        ("7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8n"),
    ]
    records = [
        PositionRecord("fixture", chess.Board(fen), chess.Move.from_uci(move))
        for fen, move in positions
    ]

    result = audit_records(records, move_to_idx)

    assert result["counts"].get("missing_targets", 0) == 0
    assert result["counts"].get("missing_legal_move_instances", 0) == 0
    assert result["rates"]["target_vocabulary_coverage"] == 1.0
    assert result["rates"]["legal_move_vocabulary_coverage"] == 1.0
