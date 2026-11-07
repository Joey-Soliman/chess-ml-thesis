"""Tests for supervised board-state and move-label alignment.

The fixture game is deliberately tiny: 1. e4 e5 2. Nf3. The expected sample
sequence is easy to inspect by hand, which makes these tests useful both as
regression protection and as executable documentation for a new contributor.
"""

from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np

from board_encoder import board_to_tensor
from dataset import ChessDataset


TEST_MOVES = ["e2e4", "e7e5", "g1f3"]
TEST_VOCAB = {move: index for index, move in enumerate(TEST_MOVES)}

# This is a complete, valid PGN containing only the three moves needed by the
# tests. Keeping it in the test file avoids depending on the 13 MB filtered PGN.
TINY_PGN = """[Event \"Alignment test\"]
[Site \"Local\"]
[Date \"2026.09.02\"]
[Round \"1\"]
[White \"White\"]
[Black \"Black\"]
[Result \"*\"]

1. e4 e5 2. Nf3 *
"""


def build_tiny_dataset(tmp_path: Path) -> ChessDataset:
    """Construct a dataset while replacing the global vocabulary dependency.

    ``ChessDataset`` normally loads ``data/processed/move_to_idx.json``. The
    patch supplies a three-move vocabulary so this unit test remains isolated,
    fast, and independent of the production vocabulary's exact indices.
    """
    pgn_path = tmp_path / "tiny_game.pgn"
    pgn_path.write_text(TINY_PGN, encoding="utf-8")

    with patch("dataset.load_move_vocab", return_value=TEST_VOCAB):
        return ChessDataset(str(pgn_path), max_games=1)


def test_tiny_game_produces_one_sample_per_move(tmp_path):
    dataset = build_tiny_dataset(tmp_path)
    assert len(dataset) == 3


def test_dataset_stores_compact_fens_instead_of_eager_float_arrays(tmp_path):
    dataset = build_tiny_dataset(tmp_path)

    fen, move_index = dataset.samples[0]
    assert isinstance(fen, str)
    assert isinstance(move_index, int)


def test_each_label_describes_the_move_after_its_saved_position(tmp_path):
    """The target must be legal before it is played, not after it is played."""
    dataset = build_tiny_dataset(tmp_path)

    for sample_index, expected_move_uci in enumerate(TEST_MOVES):
        _, target, fen = dataset[sample_index]
        board = chess.Board(fen)
        target_move = chess.Move.from_uci(expected_move_uci)

        assert target.item() == TEST_VOCAB[expected_move_uci]
        assert target_move in board.legal_moves


def test_saved_positions_follow_the_expected_move_sequence(tmp_path):
    """Check the exact position represented by each of the three samples."""
    dataset = build_tiny_dataset(tmp_path)
    expected_board = chess.Board()

    for sample_index, move_uci in enumerate(TEST_MOVES):
        tensor, _, fen = dataset[sample_index]

        assert fen == expected_board.fen()
        assert np.array_equal(tensor.numpy(), board_to_tensor(expected_board))

        # Advance only after checking the sample. This mirrors the required
        # pre-move-state -> next-move-label relationship.
        expected_board.push_uci(move_uci)


def test_all_targets_in_fixture_are_legal_in_their_positions(tmp_path):
    """A dataset build should never silently emit an illegal training target."""
    dataset = build_tiny_dataset(tmp_path)
    idx_to_move = {index: move for move, index in TEST_VOCAB.items()}

    illegal_targets = []
    for sample_index in range(len(dataset)):
        _, target, fen = dataset[sample_index]
        move = chess.Move.from_uci(idx_to_move[target.item()])
        if move not in chess.Board(fen).legal_moves:
            illegal_targets.append((sample_index, fen, move.uci()))

    assert illegal_targets == []


def test_opening_ply_exclusion_is_an_explicit_optional_setting(tmp_path):
    pgn_path = tmp_path / "tiny_game.pgn"
    pgn_path.write_text(TINY_PGN, encoding="utf-8")

    with patch("dataset.load_move_vocab", return_value=TEST_VOCAB):
        dataset = ChessDataset(
            str(pgn_path),
            max_games=1,
            skip_initial_plies=2,
        )

    assert len(dataset) == 1
    assert dataset.positions_skipped_by_ply == 2
    _, target, fen = dataset[0]
    assert target.item() == TEST_VOCAB["g1f3"]

    expected_board = chess.Board()
    expected_board.push_uci("e2e4")
    expected_board.push_uci("e7e5")
    assert fen == expected_board.fen()
