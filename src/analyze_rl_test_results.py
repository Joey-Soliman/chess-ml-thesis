"""Analyze frozen RL test results by paired seed and puzzle difficulty.

This script consumes existing per-puzzle evaluation files. It does not load a
checkpoint, run the environment, or tune either algorithm. Subgroup metrics
are first computed within each seed and then summarized across the three paired
seeds so repeated evaluation of the same puzzles is not treated as independent
model replication.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


RUN_ROOT = Path("results/runs")
OUTPUT = Path("results/summaries/rl_test_subgroup_analysis.json")
SEEDS = (42, 7, 123)
RUN_PREFIXES = {
    "DQN": "dqn_multistep_unshaped_100k_seed",
    "Double DQN": "double_dqn_multistep_unshaped_100k_seed",
}
T_CRITICAL_DF2_95 = 4.3026527297


def rating_bin(rating: int) -> str:
    if rating < 1200:
        return "<1200"
    if rating < 1600:
        return "1200-1599"
    if rating < 2000:
        return "1600-1999"
    return "2000+"


def length_bin(solution_plies: int) -> str:
    if solution_plies <= 3:
        return "3 plies"
    if solution_plies <= 5:
        return "5 plies"
    return "7+ plies"


def load_rows(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows: list[dict[str, object]] = []
        for row in csv.DictReader(stream):
            rows.append(
                {
                    "puzzle_id": row["puzzle_id"],
                    "rating": int(row["rating"]),
                    "solution_plies": int(row["solution_plies"]),
                    "first_move_correct": int(row["first_move_correct"]),
                    "solved": int(row["solved"]),
                    "decisions": int(row["decisions"]),
                    "correct_decisions": int(row["correct_decisions"]),
                }
            )
        return rows


def rates(rows: list[dict[str, object]]) -> dict[str, float | int]:
    return {
        "puzzles": len(rows),
        "solve_rate": sum(int(row["solved"]) for row in rows) / len(rows),
        "first_move_accuracy": (
            sum(int(row["first_move_correct"]) for row in rows) / len(rows)
        ),
        "decision_accuracy": (
            sum(int(row["correct_decisions"]) for row in rows)
            / sum(int(row["decisions"]) for row in rows)
        ),
    }


def mean_sd(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values),
    }


def subgroup_summary(
    seed_rows: dict[int, list[dict[str, object]]],
    classifier,
) -> dict[str, object]:
    per_seed: dict[int, dict[str, dict[str, float | int]]] = {}
    for seed, rows in seed_rows.items():
        grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            grouped[classifier(row)].append(row)
        per_seed[seed] = {label: rates(group) for label, group in grouped.items()}

    labels = sorted(set.intersection(*(set(groups) for groups in per_seed.values())))
    summary: dict[str, object] = {}
    for label in labels:
        label_summary: dict[str, object] = {
            "puzzles": per_seed[SEEDS[0]][label]["puzzles"]
        }
        for metric in ("solve_rate", "first_move_accuracy", "decision_accuracy"):
            label_summary[metric] = mean_sd(
                [float(per_seed[seed][label][metric]) for seed in SEEDS]
            )
        summary[label] = label_summary
    return summary


def paired_difference(values: list[float]) -> dict[str, object]:
    """Summarize three paired-seed differences with a descriptive t interval."""

    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half_width = T_CRITICAL_DF2_95 * sd / math.sqrt(len(values))
    return {
        "per_seed_double_dqn_minus_dqn": dict(zip(map(str, SEEDS), values)),
        "mean_difference": mean,
        "sample_sd": sd,
        "descriptive_95pct_t_interval": [mean - half_width, mean + half_width],
        "note": "Only three paired seeds; interval is descriptive and low-power.",
    }


def main() -> None:
    all_rows: dict[str, dict[int, list[dict[str, object]]]] = {}
    result: dict[str, object] = {}
    for algorithm, prefix in RUN_PREFIXES.items():
        seed_rows = {
            seed: load_rows(
                RUN_ROOT / f"{prefix}{seed}" / "test" / "per_puzzle_metrics.csv"
            )
            for seed in SEEDS
        }
        all_rows[algorithm] = seed_rows
        result[algorithm] = {
            "overall_by_seed": {
                str(seed): rates(rows) for seed, rows in seed_rows.items()
            },
            "by_rating": subgroup_summary(
                seed_rows, lambda row: rating_bin(int(row["rating"]))
            ),
            "by_solution_length": subgroup_summary(
                seed_rows,
                lambda row: length_bin(int(row["solution_plies"])),
            ),
        }

    paired: dict[str, object] = {}
    metric_names = ("solve_rate", "first_move_accuracy", "decision_accuracy")
    for metric in metric_names:
        differences = []
        for seed in SEEDS:
            dqn_rate = float(rates(all_rows["DQN"][seed])[metric])
            double_rate = float(rates(all_rows["Double DQN"][seed])[metric])
            differences.append(double_rate - dqn_rate)
        paired[metric] = paired_difference(differences)
    result["paired_seed_comparison"] = paired

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved RL subgroup analysis to {OUTPUT}")


if __name__ == "__main__":
    main()
