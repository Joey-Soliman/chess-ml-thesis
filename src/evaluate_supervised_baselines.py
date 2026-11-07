"""Evaluate transparent non-neural baselines on the frozen game splits.

The frequency baseline learns only global move counts from the training split;
it never reads validation or test targets while fitting. At evaluation time it
ranks the legal moves in a position by those training counts. The random-legal
baseline is reported analytically as expected accuracy, avoiding sampling
noise: with ``n`` legal moves, expected top-k accuracy is ``min(k, n) / n``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import chess

from audit_state_and_vocabulary import iter_game_positions


DEFAULT_SPLIT_DIR = Path(
    "data/splits/supervised_exclude_bullet_coordinated_seed42"
)
DEFAULT_OUTPUT = Path("results/summaries/supervised_baselines.json")
TOP_K_VALUES = (1, 3, 5)


def fit_move_frequencies(train_pgn: Path) -> Counter[str]:
    """Count human target moves using the training split only."""

    return Counter(
        record.target.uci()
        for record in iter_game_positions(train_pgn, "train")
    )


def rank_legal_moves(
    board: chess.Board, move_counts: Counter[str]
) -> list[str]:
    """Rank legal moves by training frequency with deterministic tie-breaking."""

    legal_moves = [move.uci() for move in board.legal_moves]
    return sorted(legal_moves, key=lambda move: (-move_counts[move], move))


def evaluate_baselines(
    pgn_path: Path,
    split_name: str,
    move_counts: Counter[str],
) -> dict[str, object]:
    """Return frequency accuracy and expected random-legal accuracy."""

    total = 0
    frequency_correct = {top_k: 0 for top_k in TOP_K_VALUES}
    random_expected = {top_k: 0.0 for top_k in TOP_K_VALUES}

    for record in iter_game_positions(pgn_path, split_name):
        total += 1
        ranked = rank_legal_moves(record.board, move_counts)
        target = record.target.uci()
        legal_count = len(ranked)
        for top_k in TOP_K_VALUES:
            cutoff = min(top_k, legal_count)
            frequency_correct[top_k] += int(target in ranked[:cutoff])
            random_expected[top_k] += cutoff / legal_count

    return {
        "positions": total,
        "frequency_baseline": {
            f"masked_top{top_k}_accuracy": frequency_correct[top_k] / total
            for top_k in TOP_K_VALUES
        },
        "random_legal_expected": {
            f"masked_top{top_k}_accuracy": random_expected[top_k] / total
            for top_k in TOP_K_VALUES
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    frequencies = fit_move_frequencies(arguments.split_dir / "train.pgn")
    result: dict[str, object] = {
        "fit_split": str(arguments.split_dir / "train.pgn"),
        "unique_moves_observed_in_training": len(frequencies),
        "top_training_moves": frequencies.most_common(10),
    }
    for split_name, filename in (
        ("validation", "validation.pgn"),
        ("test", "test.pgn"),
    ):
        result[split_name] = evaluate_baselines(
            arguments.split_dir / filename,
            split_name,
            frequencies,
        )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved baseline results to {arguments.output}")


if __name__ == "__main__":
    main()
