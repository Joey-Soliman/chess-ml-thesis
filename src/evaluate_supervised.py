"""Evaluate a saved supervised CNN on an explicitly defined PGN subset.

Training and evaluation data policies must be kept separate. In particular,
this command lets two checkpoints be scored on the same post-opening subset,
which is required for a fair all-plies-versus-skip-opening comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ChessDataset
from model import ChessCNN
from train_supervised import evaluate, load_move_maps


def evaluate_checkpoint(
    checkpoint_path: str,
    pgn_path: str,
    output_dir: str,
    *,
    skip_initial_plies: int = 0,
    batch_size: int = 64,
    max_games: int | None = None,
) -> dict[str, object]:
    """Load one immutable checkpoint and write aggregate evaluation metrics."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    move_to_idx, idx_to_move = load_move_maps()

    # The cutoff belongs to the evaluation dataset, not the checkpoint. This
    # allows differently trained models to be compared on identical positions.
    dataset = ChessDataset(
        pgn_path,
        max_games=max_games,
        skip_initial_plies=skip_initial_plies,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ChessCNN(num_moves=len(move_to_idx)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate(
        model,
        dataloader,
        nn.CrossEntropyLoss(),
        device,
        move_to_idx,
        idx_to_move,
    )
    result: dict[str, object] = {
        "checkpoint": str(Path(checkpoint_path)),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_config": checkpoint.get("config", {}),
        "pgn": str(Path(pgn_path)),
        "games": dataset.games_processed,
        "positions": len(dataset),
        "skip_initial_plies": skip_initial_plies,
        **metrics,
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "aggregate_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Positions: {len(dataset)}")
    print(f"Raw top-1 accuracy: {metrics['raw_top1_accuracy']:.4f}")
    print(f"Masked top-1 accuracy: {metrics['masked_top1_accuracy']:.4f}")
    print(f"Masked top-3 accuracy: {metrics['masked_top3_accuracy']:.4f}")
    print(f"Saved evaluation artifacts to {destination}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a supervised CNN checkpoint on a fixed PGN subset."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pgn", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--skip-initial-plies", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-games", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        pgn_path=args.pgn,
        output_dir=args.output_dir,
        skip_initial_plies=args.skip_initial_plies,
        batch_size=args.batch_size,
        max_games=args.max_games,
    )
