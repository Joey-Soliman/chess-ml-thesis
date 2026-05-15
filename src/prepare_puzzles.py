# src/prepare_puzzles.py

import csv
import zstandard as zstd
from pathlib import Path


INPUT_PATH = "data/puzzles/lichess_db_puzzle.csv.zst"
OUTPUT_PATH = "data/puzzles/one_move_tactics.csv"
MAX_PUZZLES = 25000


def prepare_puzzles():
    Path("data/puzzles").mkdir(parents=True, exist_ok=True)

    count = 0

    with open(INPUT_PATH, "rb") as compressed:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(compressed) as reader:
            text_stream = reader.read().decode("utf-8", errors="ignore").splitlines()
            csv_reader = csv.DictReader(text_stream)

            with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as out:
                fieldnames = ["fen", "solution_move"]
                writer = csv.DictWriter(out, fieldnames=fieldnames)
                writer.writeheader()

                for row in csv_reader:
                    fen = row["FEN"]
                    moves = row["Moves"].split()

                    if len(moves) == 0:
                        continue

                    # First solution move only
                    solution_move = moves[0]

                    writer.writerow({
                        "fen": fen,
                        "solution_move": solution_move
                    })

                    count += 1

                    if count >= MAX_PUZZLES:
                        break

    print(f"Saved {count} puzzles to {OUTPUT_PATH}")


if __name__ == "__main__":
    prepare_puzzles()