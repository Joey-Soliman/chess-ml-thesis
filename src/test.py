import chess.pgn

count = 0

with open("data/filtered/lichess_2026_02_elo2000plus.pgn", "r", encoding="utf-8", errors="ignore") as f:
    while True:
        game = chess.pgn.read_game(f)
        if game is None:
            break
        count += 1

print("Total games in file:", count)