"""Create reproducible final summary tables from immutable run artifacts.

The script keeps native-task and transfer metrics separate.  Supervised
accuracy on recorded game moves and RL puzzle solve rate measure different
objectives, so placing them in the same numeric ranking would be misleading.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SUMMARIES = ROOT / "results" / "summaries"
SEEDS = (42, 7, 123)
SUPERVISED_STEM = "supervised_cnn_exclude_bullet_allplies_lr3e4_wd1e4_seed"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(values: list[float]) -> tuple[float, float]:
    """Return arithmetic mean and sample standard deviation."""

    return mean(values), stdev(values)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def supervised_test_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        path = RUNS / f"{SUPERVISED_STEM}{seed}" / "test" / "aggregate_metrics.json"
        result = read_json(path)
        rows.append(
            {
                "seed": seed,
                "checkpoint_epoch": result["checkpoint_epoch"],
                "games": result["games"],
                "positions": result["positions"],
                "raw_top1_accuracy": result["raw_top1_accuracy"],
                "raw_top3_accuracy": result["raw_top3_accuracy"],
                "raw_legal_move_rate": result["raw_legal_move_rate"],
                "masked_top1_accuracy": result["masked_top1_accuracy"],
                "masked_top3_accuracy": result["masked_top3_accuracy"],
            }
        )
    return rows


def transfer_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        path = RUNS / f"{SUPERVISED_STEM}{seed}" / "transfer_puzzles.json"
        result = read_json(path)
        rows.append(
            {
                "approach": "supervised_cnn",
                "seed": seed,
                "source_training_domain": "human_games",
                "transfer_evaluation_domain": "puzzles",
                "positions": result["positions"],
                "masked_top1_accuracy": result["masked_top1_accuracy"],
                "masked_top3_accuracy": result["masked_top3_accuracy"],
                "raw_legal_move_rate": result["raw_legal_move_rate"],
            }
        )

    for algorithm in ("dqn", "double_dqn"):
        for seed in SEEDS:
            path = (
                RUNS
                / f"{algorithm}_multistep_unshaped_100k_seed{seed}"
                / "transfer_games.json"
            )
            result = read_json(path)
            rows.append(
                {
                    "approach": algorithm,
                    "seed": seed,
                    "source_training_domain": "tactical_puzzles",
                    "transfer_evaluation_domain": "human_games",
                    "positions": result["positions"],
                    "masked_top1_accuracy": result["masked_top1_accuracy"],
                    "masked_top3_accuracy": result["masked_top3_accuracy"],
                    "raw_legal_move_rate": result["raw_legal_move_rate"],
                }
            )
    return rows


def aggregate_rows(
    rows: list[dict[str, Any]],
    group_key: str,
    metrics: tuple[str, ...],
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[group_key]), []).append(row)

    summary: list[dict[str, Any]] = []
    for group, group_rows in groups.items():
        item: dict[str, Any] = {group_key: group, "seeds": len(group_rows)}
        for metric in metrics:
            values = [float(row[metric]) for row in group_rows]
            metric_mean, metric_sd = aggregate(values)
            item[f"{metric}_mean"] = metric_mean
            item[f"{metric}_sample_sd"] = metric_sd
        summary.append(item)
    return summary


def main() -> None:
    supervised = supervised_test_rows()
    supervised_fields = list(supervised[0])
    write_csv(
        SUMMARIES / "supervised_final_test_seed_results.csv",
        supervised_fields,
        supervised,
    )
    supervised_aggregate = aggregate_rows(
        [{"approach": "supervised_cnn", **row} for row in supervised],
        "approach",
        (
            "raw_top1_accuracy",
            "raw_top3_accuracy",
            "raw_legal_move_rate",
            "masked_top1_accuracy",
            "masked_top3_accuracy",
        ),
    )
    write_csv(
        SUMMARIES / "supervised_final_test_summary.csv",
        list(supervised_aggregate[0]),
        supervised_aggregate,
    )

    transfer = transfer_rows()
    write_csv(
        SUMMARIES / "transfer_evaluation_seed_results.csv",
        list(transfer[0]),
        transfer,
    )
    transfer_aggregate = aggregate_rows(
        transfer,
        "approach",
        ("masked_top1_accuracy", "masked_top3_accuracy", "raw_legal_move_rate"),
    )
    write_csv(
        SUMMARIES / "transfer_evaluation_summary.csv",
        list(transfer_aggregate[0]),
        transfer_aggregate,
    )

    print(f"Wrote final summaries to {SUMMARIES}")


if __name__ == "__main__":
    main()
