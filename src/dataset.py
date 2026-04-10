import chess.pgn
import torch
from torch.utils.data import Dataset
import json
from board_encoder import board_to_tensor


def load_move_vocab():
    with open("data/processed/move_to_idx.json", "r") as f:
        move_to_idx = json.load(f)

    return move_to_idx


class ChessDataset(Dataset):
    def __init__(self, pgn_path, max_games=1000):
        self.samples = []
        self.move_to_idx = load_move_vocab()

        print("Building dataset...")

        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
            for i in range(max_games):
                game = chess.pgn.read_game(f)
                if game is None:
                    break

                board = game.board()

                for move in game.mainline_moves():
                    move_uci = move.uci()

                    # Skip moves not in vocab (rare but possible)
                    if move_uci not in self.move_to_idx:
                        board.push(move)
                        continue

                    board_tensor = board_to_tensor(board)
                    move_idx = self.move_to_idx[move_uci]

                    self.samples.append((board_tensor, move_idx, board.fen()))

                    board.push(move)

                if i % 100 == 0:
                    print(f"Processed {i} games...")

        print(f"Total samples: {len(self.samples)}")


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        board_tensor, move_idx, fen = self.samples[idx]

        return (
            torch.tensor(board_tensor, dtype=torch.float32),
            torch.tensor(move_idx, dtype=torch.long),
            fen
        )


if __name__ == "__main__":
    dataset = ChessDataset(
        pgn_path="data/filtered/lichess_2026_02_elo2000plus.pgn",
        max_games=100
    )

    print("Dataset size:", len(dataset))

    x, y = dataset[0]
    print("Input shape:", x.shape)
    print("Label:", y)