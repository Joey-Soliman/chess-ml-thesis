"""Lazy supervised dataset built from already game-disjoint PGN splits."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import chess.pgn
import torch
from torch.utils.data import Dataset

from board_encoder import board_to_tensor


DEFAULT_MOVE_VOCAB = Path("data/processed/move_to_idx.json")


def load_move_vocab(path: str | Path = DEFAULT_MOVE_VOCAB) -> dict[str, int]:
    with Path(path).open("r", encoding="utf-8") as move_file:
        return json.load(move_file)


class ChessDataset(Dataset):
    """Map each pre-move board position to the human move played next.

    Complete games must be assigned to train/validation/test before creating
    these objects. This class never performs a random position-level split.

    FEN strings and integer labels are stored instead of full float tensors,
    reducing persistent dataset memory substantially. Board tensors are built
    on demand in ``__getitem__``.
    """

    def __init__(
        self,
        pgn_path: str | Path,
        max_games: int | None = None,
        *,
        skip_initial_plies: int = 0,
        move_vocab_path: str | Path = DEFAULT_MOVE_VOCAB,
        strict_vocab: bool = True,
    ) -> None:
        if max_games is not None and max_games <= 0:
            raise ValueError("max_games must be positive or None")
        if skip_initial_plies < 0:
            raise ValueError("skip_initial_plies cannot be negative")

        self.pgn_path = Path(pgn_path)
        self.skip_initial_plies = skip_initial_plies
        self.move_to_idx = load_move_vocab(move_vocab_path)
        self.samples: list[tuple[str, int]] = []
        self.games_processed = 0
        self.positions_skipped_by_ply = 0
        self.positions_missing_from_vocab = 0

        with self.pgn_path.open("r", encoding="utf-8", errors="ignore") as stream:
            while max_games is None or self.games_processed < max_games:
                game = chess.pgn.read_game(stream)
                if game is None:
                    break

                self.games_processed += 1
                board = game.board()

                for ply_index, move in enumerate(game.mainline_moves()):
                    move_uci = move.uci()

                    if ply_index < skip_initial_plies:
                        self.positions_skipped_by_ply += 1
                        board.push(move)
                        continue

                    move_index = self.move_to_idx.get(move_uci)
                    if move_index is None:
                        self.positions_missing_from_vocab += 1
                        if strict_vocab:
                            raise ValueError(
                                f"Move {move_uci!r} from game {self.games_processed} "
                                "is absent from the move vocabulary"
                            )
                        board.push(move)
                        continue

                    # The FEN is captured before the target move, preserving the
                    # supervised mapping state -> human move.
                    self.samples.append((board.fen(), move_index))
                    board.push(move)

        if not self.samples:
            raise ValueError(f"No supervised positions were built from {self.pgn_path}")

        print(
            f"Built {len(self.samples)} positions from {self.games_processed} games "
            f"in {self.pgn_path} (skipped opening plies: "
            f"{self.positions_skipped_by_ply})."
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        fen, move_index = self.samples[index]
        board = chess.Board(fen)
        return (
            torch.tensor(board_to_tensor(board), dtype=torch.float32),
            torch.tensor(move_index, dtype=torch.long),
            fen,
        )
