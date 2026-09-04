"""Tests for the neural-network board representation.

These tests are intentionally small and explicit. Their purpose is to record
the meaning of every part of the 13-plane tensor so a future refactor cannot
silently reverse the board, exchange colors, or lose side-to-move information.
"""

import chess
import numpy as np

from board_encoder import PIECE_TO_INDEX, board_to_tensor


def test_initial_position_has_expected_shape_and_type():
    """A model input must always have 13 float32 planes of size 8 by 8."""
    tensor = board_to_tensor(chess.Board())

    assert tensor.shape == (13, 8, 8)
    assert tensor.dtype == np.float32


def test_initial_position_has_correct_piece_counts():
    """Each piece plane should contain exactly the pieces on the board."""
    tensor = board_to_tensor(chess.Board())

    expected_counts = {
        (chess.PAWN, chess.WHITE): 8,
        (chess.KNIGHT, chess.WHITE): 2,
        (chess.BISHOP, chess.WHITE): 2,
        (chess.ROOK, chess.WHITE): 2,
        (chess.QUEEN, chess.WHITE): 1,
        (chess.KING, chess.WHITE): 1,
        (chess.PAWN, chess.BLACK): 8,
        (chess.KNIGHT, chess.BLACK): 2,
        (chess.BISHOP, chess.BLACK): 2,
        (chess.ROOK, chess.BLACK): 2,
        (chess.QUEEN, chess.BLACK): 1,
        (chess.KING, chess.BLACK): 1,
    }

    for piece, expected_count in expected_counts.items():
        plane = PIECE_TO_INDEX[piece]
        assert int(tensor[plane].sum()) == expected_count


def test_known_squares_map_to_expected_rows_and_columns():
    """The encoder uses rank as row and file as column.

    In zero-based array coordinates, e1 is row 0/column 4 and e8 is
    row 7/column 4. Checking both ends of the board catches vertical flips.
    """
    tensor = board_to_tensor(chess.Board())

    white_king_plane = PIECE_TO_INDEX[(chess.KING, chess.WHITE)]
    black_king_plane = PIECE_TO_INDEX[(chess.KING, chess.BLACK)]

    assert tensor[white_king_plane, 0, 4] == 1.0  # White king on e1.
    assert tensor[black_king_plane, 7, 4] == 1.0  # Black king on e8.


def test_empty_square_is_zero_in_every_piece_plane():
    """The central square e4 is empty in the standard initial position."""
    tensor = board_to_tensor(chess.Board())
    e4_row = chess.square_rank(chess.E4)
    e4_col = chess.square_file(chess.E4)

    assert np.all(tensor[:12, e4_row, e4_col] == 0.0)


def test_side_to_move_plane_changes_after_white_moves():
    """Plane 12 is all ones for White to move and all zeros for Black."""
    board = chess.Board()
    white_to_move = board_to_tensor(board)
    assert np.all(white_to_move[12] == 1.0)

    board.push_uci("e2e4")
    black_to_move = board_to_tensor(board)
    assert np.all(black_to_move[12] == 0.0)


def test_piece_moves_from_source_square_to_destination_square():
    """After e2-e4, the white pawn must move in the encoded tensor too."""
    board = chess.Board()
    board.push_uci("e2e4")
    tensor = board_to_tensor(board)
    pawn_plane = PIECE_TO_INDEX[(chess.PAWN, chess.WHITE)]

    assert tensor[pawn_plane, chess.square_rank(chess.E2), chess.square_file(chess.E2)] == 0.0
    assert tensor[pawn_plane, chess.square_rank(chess.E4), chess.square_file(chess.E4)] == 1.0
