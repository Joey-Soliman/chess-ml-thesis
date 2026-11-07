"""Train the supervised CNN on pre-split, game-disjoint PGN files."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ChessDataset
from model import ChessCNN


@dataclass(frozen=True)
class SupervisedConfig:
    train_pgn: str = "data/splits/supervised_include_bullet_seed42/train.pgn"
    validation_pgn: str = (
        "data/splits/supervised_include_bullet_seed42/validation.pgn"
    )
    epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 0.001
    # Zero preserves the original Adam behavior. Positive values enable the
    # controlled L2-style regularization experiment through Adam weight decay.
    weight_decay: float = 0.0
    seed: int = 42
    skip_initial_plies: int = 0
    max_train_games: int | None = None
    max_validation_games: int | None = None
    run_name: str | None = None


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_move_maps() -> tuple[dict[str, int], dict[str, str]]:
    with Path("data/processed/move_to_idx.json").open(
        "r", encoding="utf-8"
    ) as move_file:
        move_to_idx = json.load(move_file)
    with Path("data/processed/idx_to_move.json").open(
        "r", encoding="utf-8"
    ) as move_file:
        idx_to_move = json.load(move_file)
    return move_to_idx, idx_to_move


def legal_action_indices(
    fen: str,
    move_to_idx: dict[str, int],
) -> list[int]:
    board = chess.Board(fen)
    return [move_to_idx[move.uci()] for move in board.legal_moves]


def evaluate(
    model: ChessCNN,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    move_to_idx: dict[str, int],
    idx_to_move: dict[str, str],
) -> dict[str, float]:
    """Evaluate raw classification and deployment-style legal-masked accuracy."""

    model.eval()
    total_loss = 0.0
    total_samples = 0
    raw_top1_correct = 0
    raw_top3_correct = 0
    raw_top5_correct = 0
    raw_legal = 0
    masked_top1_correct = 0
    masked_top3_correct = 0
    masked_top5_correct = 0

    with torch.no_grad():
        for states, targets, fens in dataloader:
            states = states.to(device)
            targets = targets.to(device)
            logits = model(states)
            loss = criterion(logits, targets)

            batch_size = states.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            raw_top1 = torch.argmax(logits, dim=1)
            raw_top3 = torch.topk(logits, k=3, dim=1).indices
            raw_top5 = torch.topk(logits, k=5, dim=1).indices
            raw_top1_correct += (raw_top1 == targets).sum().item()
            raw_top3_correct += raw_top3.eq(targets.unsqueeze(1)).any(dim=1).sum().item()
            raw_top5_correct += raw_top5.eq(targets.unsqueeze(1)).any(dim=1).sum().item()

            for row_index, fen in enumerate(fens):
                raw_move = idx_to_move[str(raw_top1[row_index].item())]
                board = chess.Board(fen)
                raw_legal += int(chess.Move.from_uci(raw_move) in board.legal_moves)

                legal_indices = legal_action_indices(fen, move_to_idx)
                legal_tensor = torch.tensor(
                    legal_indices,
                    dtype=torch.long,
                    device=device,
                )
                legal_logits = logits[row_index, legal_tensor]
                top_k = min(5, len(legal_indices))
                best_positions = torch.topk(legal_logits, k=top_k).indices
                masked_predictions = legal_tensor[best_positions]
                target = targets[row_index]

                masked_top1_correct += int(masked_predictions[0] == target)
                masked_top3_correct += int(
                    (masked_predictions[: min(3, len(legal_indices))] == target).any()
                )
                masked_top5_correct += int((masked_predictions == target).any())

    return {
        "loss": total_loss / total_samples,
        "raw_top1_accuracy": raw_top1_correct / total_samples,
        "raw_top3_accuracy": raw_top3_correct / total_samples,
        "raw_top5_accuracy": raw_top5_correct / total_samples,
        "raw_legal_move_rate": raw_legal / total_samples,
        "masked_top1_accuracy": masked_top1_correct / total_samples,
        "masked_top3_accuracy": masked_top3_correct / total_samples,
        "masked_top5_accuracy": masked_top5_correct / total_samples,
    }


def save_checkpoint(
    path: Path,
    model: ChessCNN,
    optimizer: torch.optim.Optimizer,
    config: SupervisedConfig,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "approach": "supervised_cnn_behavioral_cloning",
            "config": asdict(config),
            "validation_metrics": metrics,
        },
        path,
    )


def append_metrics(path: Path, row: dict[str, Any]) -> None:
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(row))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def train(config: SupervisedConfig) -> Path:
    set_global_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    move_to_idx, idx_to_move = load_move_maps()

    opening_label = f"skip{config.skip_initial_plies}" if config.skip_initial_plies else "allplies"
    run_name = config.run_name or f"supervised_cnn_{opening_label}_seed{config.seed}"
    run_dir = Path("results/runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n",
        encoding="utf-8",
    )

    train_dataset = ChessDataset(
        config.train_pgn,
        max_games=config.max_train_games,
        skip_initial_plies=config.skip_initial_plies,
    )
    validation_dataset = ChessDataset(
        config.validation_pgn,
        max_games=config.max_validation_games,
        skip_initial_plies=config.skip_initial_plies,
    )

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = ChessCNN(num_moves=len(move_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    print(f"Run: {run_name}")
    print(f"Device: {device}")
    print(
        f"Positions: {len(train_dataset)} train, "
        f"{len(validation_dataset)} validation"
    )

    metrics_path = run_dir / "epoch_metrics.csv"
    best_path = run_dir / "best.pt"
    latest_path = run_dir / "latest.pt"
    best_masked_top1 = -1.0
    final_metrics: dict[str, float] = {}

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for states, targets, _ in train_loader:
            states = states.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(states)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * states.size(0)
            total_correct += (torch.argmax(logits, dim=1) == targets).sum().item()
            total_samples += states.size(0)

        train_loss = total_loss / total_samples
        train_accuracy = total_correct / total_samples
        final_metrics = evaluate(
            model,
            validation_loader,
            criterion,
            device,
            move_to_idx,
            idx_to_move,
        )

        row: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "epoch": epoch,
            "train_loss": train_loss,
            "train_raw_top1_accuracy": train_accuracy,
            **{f"validation_{key}": value for key, value in final_metrics.items()},
        }
        append_metrics(metrics_path, row)

        print(
            f"Epoch {epoch}/{config.epochs} | train_loss={train_loss:.4f} | "
            f"train_top1={train_accuracy:.4f} | "
            f"val_raw_top1={final_metrics['raw_top1_accuracy']:.4f} | "
            f"val_masked_top1={final_metrics['masked_top1_accuracy']:.4f} | "
            f"val_legal={final_metrics['raw_legal_move_rate']:.4f}"
        )

        if final_metrics["masked_top1_accuracy"] > best_masked_top1:
            best_masked_top1 = final_metrics["masked_top1_accuracy"]
            save_checkpoint(best_path, model, optimizer, config, epoch, final_metrics)

    save_checkpoint(latest_path, model, optimizer, config, config.epochs, final_metrics)
    print(f"Saved run artifacts to {run_dir}")
    return run_dir


def parse_args() -> SupervisedConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pgn", default=SupervisedConfig.train_pgn)
    parser.add_argument("--validation-pgn", default=SupervisedConfig.validation_pgn)
    parser.add_argument("--epochs", type=int, default=SupervisedConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=SupervisedConfig.batch_size)
    parser.add_argument("--learning-rate", type=float, default=SupervisedConfig.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=SupervisedConfig.weight_decay)
    parser.add_argument("--seed", type=int, default=SupervisedConfig.seed)
    parser.add_argument(
        "--skip-initial-plies", type=int, default=SupervisedConfig.skip_initial_plies
    )
    parser.add_argument("--max-train-games", type=int)
    parser.add_argument("--max-validation-games", type=int)
    parser.add_argument("--run-name")
    return SupervisedConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
