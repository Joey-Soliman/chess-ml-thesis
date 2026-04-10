import chess.pgn


def preview_games(pgn_path: str, num_games: int = 3) -> None:
    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
        for i in range(num_games):
            game = chess.pgn.read_game(f)
            if game is None:
                break

            print(f"\nGame {i+1}")
            print("White:", game.headers.get("White"))
            print("Black:", game.headers.get("Black"))
            print("WhiteElo:", game.headers.get("WhiteElo"))
            print("BlackElo:", game.headers.get("BlackElo"))
            print("Result:", game.headers.get("Result"))

            board = game.board()
            for j, move in enumerate(game.mainline_moves()):
                if j >= 5:
                    break
                print("Board FEN before move:", board.fen())
                print("Move:", move.uci())
                board.push(move)


if __name__ == "__main__":
    preview_games("data/filtered/lichess_2026_02_elo2000plus.pgn")