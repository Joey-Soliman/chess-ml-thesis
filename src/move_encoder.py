import chess.pgn
from pathlib import Path
import json


def build_move_vocab(pgn_path: str, max_games: int = 5000):
    move_set = set()

    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
        for i in range(max_games):
            game = chess.pgn.read_game(f)
            if game is None:
                break

            board = game.board()

            for move in game.mainline_moves():
                move_uci = move.uci()
                move_set.add(move_uci)
                board.push(move)

            if i % 500 == 0:
                print(f"Processed {i} games...")

    print(f"Total unique moves: {len(move_set)}")

    move_list = sorted(list(move_set))

    move_to_idx = {move: idx for idx, move in enumerate(move_list)}
    idx_to_move = {idx: move for move, idx in move_to_idx.items()}

    return move_to_idx, idx_to_move


def save_vocab(move_to_idx, idx_to_move):
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    with open("data/processed/move_to_idx.json", "w") as f:
        json.dump(move_to_idx, f)

    with open("data/processed/idx_to_move.json", "w") as f:
        json.dump(idx_to_move, f)


if __name__ == "__main__":
    pgn_path = "data/filtered/lichess_2026_02_elo2000plus.pgn"

    move_to_idx, idx_to_move = build_move_vocab(pgn_path)

    save_vocab(move_to_idx, idx_to_move)

    print("Saved move vocabulary.")