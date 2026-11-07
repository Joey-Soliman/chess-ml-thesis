"""Integrity tests for the saved UCI move vocabulary.

The network predicts an integer class, while chess evaluation needs a UCI move
such as ``e2e4``. These tests guarantee that encoding and decoding agree. A
mapping mismatch would make otherwise correct predictions appear incorrect or
illegal, so the suite treats it as a hard failure.
"""

import json
from pathlib import Path

import chess

from move_encoder import build_complete_move_vocab


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MOVE_TO_IDX_PATH = PROJECT_ROOT / "data" / "processed" / "move_to_idx.json"
IDX_TO_MOVE_PATH = PROJECT_ROOT / "data" / "processed" / "idx_to_move.json"


def load_saved_vocabularies():
    """Load both mappings exactly as the training and evaluation scripts do."""
    with MOVE_TO_IDX_PATH.open("r", encoding="utf-8") as stream:
        move_to_idx = json.load(stream)
    with IDX_TO_MOVE_PATH.open("r", encoding="utf-8") as stream:
        idx_to_move = json.load(stream)
    return move_to_idx, idx_to_move


def test_saved_vocabularies_are_exact_inverses():
    """Every encoded move must decode to the original UCI string."""
    move_to_idx, idx_to_move = load_saved_vocabularies()

    assert len(move_to_idx) == len(idx_to_move)
    for move_uci, move_idx in move_to_idx.items():
        # JSON object keys are strings, including integer-looking keys.
        assert idx_to_move[str(move_idx)] == move_uci


def test_move_indices_are_unique_and_contiguous():
    """The model output columns should be numbered 0 through N-1 with no gaps."""
    move_to_idx, _ = load_saved_vocabularies()
    indices = list(move_to_idx.values())

    assert len(indices) == len(set(indices))
    assert sorted(indices) == list(range(len(indices)))


def test_every_vocabulary_entry_is_valid_uci_syntax():
    """Parsing catches malformed coordinates and invalid promotion suffixes.

    A syntactically valid move does not have to be legal in every position; it
    only needs to be representable as a python-chess Move object.
    """
    move_to_idx, _ = load_saved_vocabularies()

    for move_uci in move_to_idx:
        parsed_move = chess.Move.from_uci(move_uci)
        assert parsed_move.uci() == move_uci


def test_promotion_moves_keep_their_promotion_piece():
    """Promotion labels must distinguish queen, rook, bishop, and knight moves."""
    move_to_idx, idx_to_move = load_saved_vocabularies()
    promotion_moves = [move for move in move_to_idx if len(move) == 5]

    # The current saved vocabulary contains promotions. This assertion ensures
    # a future vocabulary build does not accidentally strip their fifth letter.
    assert promotion_moves
    for move_uci in promotion_moves:
        assert move_uci[-1] in {"q", "r", "b", "n"}
        assert idx_to_move[str(move_to_idx[move_uci])] == move_uci


def test_complete_vocabulary_has_stable_expected_size():
    """The shared action space is independent of which games were sampled."""

    move_to_idx, idx_to_move = build_complete_move_vocab()

    assert len(move_to_idx) == len(idx_to_move) == 4208
    assert sorted(move_to_idx.values()) == list(range(4208))


def test_complete_vocabulary_contains_ordinary_castling_and_promotion_moves():
    move_to_idx, _ = build_complete_move_vocab()

    expected_moves = {
        "e2e4",  # ordinary pawn move
        "g1f3",  # knight move
        "e1g1",  # kingside castling representation
        "e5d6",  # possible en-passant representation
        "a7a8q",  # straight promotion
        "b7a8n",  # capture underpromotion
        "h2g1r",  # Black capture promotion
    }

    assert expected_moves.issubset(move_to_idx)


def test_every_legal_move_in_representative_positions_is_encodable():
    move_to_idx, _ = build_complete_move_vocab()
    boards = [
        chess.Board(),
        chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1"),
        chess.Board("8/P6k/8/8/8/8/7p/K7 w - - 0 1"),
    ]

    for board in boards:
        assert {move.uci() for move in board.legal_moves}.issubset(move_to_idx)
