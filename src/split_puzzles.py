# src/split_puzzles.py

import csv
import random
from pathlib import Path


INPUT_PATH = "data/puzzles/one_move_tactics.csv"
TRAIN_PATH = "data/puzzles/train_puzzles.csv"
VAL_PATH = "data/puzzles/val_puzzles.csv"

TRAIN_RATIO = 0.8
SEED = 42


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_puzzles():
    Path("data/puzzles").mkdir(parents=True, exist_ok=True)

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    random.seed(SEED)
    random.shuffle(rows)

    split_idx = int(len(rows) * TRAIN_RATIO)

    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    write_csv(TRAIN_PATH, train_rows, fieldnames)
    write_csv(VAL_PATH, val_rows, fieldnames)

    print(f"Total puzzles: {len(rows)}")
    print(f"Train puzzles: {len(train_rows)}")
    print(f"Validation puzzles: {len(val_rows)}")
    print(f"Saved train split to {TRAIN_PATH}")
    print(f"Saved validation split to {VAL_PATH}")


if __name__ == "__main__":
    split_puzzles()