"""Cross-evaluate any project checkpoint on games or puzzle positions.

The supervised CNN, DQN, and Double DQN all use the same ``ChessCNN`` output
space.  This script therefore loads their checkpoints through one path and
measures how well their ranked move scores transfer to the other data domain.

Cross-evaluation does *not* replace native evaluation.  On games, agreement
means matching the recorded human move.  On puzzles, agreement means matching
the first recorded solution move.  These are transfer measurements rather
than proof of general chess strength.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

import chess
import torch

from board_encoder import board_to_tensor
from dataset import ChessDataset, load_move_vocab
from model import ChessCNN


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    num_moves: int,
) -> tuple[ChessCNN, dict[str, Any]]:
    """Load either a supervised or RL self-describing checkpoint."""

    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(saved, dict) or "model_state_dict" not in saved:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not contain model_state_dict"
        )

    model = ChessCNN(num_moves=num_moves).to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    metadata = {key: value for key, value in saved.items() if key != "model_state_dict"}
    return model, metadata


def checkpoint_label(metadata: dict[str, Any]) -> str:
    """Return a stable human-readable approach name for result tables."""

    if metadata.get("algorithm"):
        return str(metadata["algorithm"])
    if metadata.get("approach"):
        return str(metadata["approach"])
    return "unknown"


def game_samples(
    pgn_path: Path,
    *,
    max_games: int | None = None,
) -> Iterator[tuple[str, int, str]]:
    """Yield game positions using the same mapping as supervised training."""

    dataset = ChessDataset(pgn_path, max_games=max_games)
    for fen, target in dataset.samples:
        yield fen, target, ""


def puzzle_samples(
    puzzle_csv: Path,
    move_to_idx: dict[str, int],
) -> Iterator[tuple[str, int, str]]:
    """Yield the agent-facing FEN and first solver move for each puzzle."""

    with puzzle_csv.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            fen = row["fen"].strip()
            target_move = row["solution_move"].strip()
            target_index = move_to_idx.get(target_move)
            if target_index is None:
                # A target outside the shared action vocabulary cannot be
                # scored fairly by any of the three approaches.
                continue
            board = chess.Board(fen)
            move = chess.Move.from_uci(target_move)
            if move not in board.legal_moves:
                continue
            yield fen, target_index, row.get("puzzle_id", "")


def batched(
    samples: Iterable[tuple[str, int, str]],
    batch_size: int,
) -> Iterator[list[tuple[str, int, str]]]:
    batch: list[tuple[str, int, str]] = []
    for sample in samples:
        batch.append(sample)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def evaluate_samples(
    model: ChessCNN,
    samples: Iterable[tuple[str, int, str]],
    move_to_idx: dict[str, int],
    idx_to_move: dict[str, str],
    device: torch.device,
    *,
    batch_size: int = 256,
) -> dict[str, float | int]:
    """Measure raw and legal-masked move agreement on a fixed sample stream."""

    total = 0
    raw_top1_correct = 0
    raw_top3_correct = 0
    raw_legal = 0
    masked_top1_correct = 0
    masked_top3_correct = 0

    with torch.no_grad():
        for batch in batched(samples, batch_size):
            states = torch.stack(
                [
                    torch.tensor(
                        board_to_tensor(chess.Board(fen)),
                        dtype=torch.float32,
                    )
                    for fen, _, _ in batch
                ]
            ).to(device)
            targets = torch.tensor(
                [target for _, target, _ in batch],
                dtype=torch.long,
                device=device,
            )
            scores = model(states)
            raw_top1 = torch.argmax(scores, dim=1)
            raw_top3 = torch.topk(scores, k=3, dim=1).indices

            raw_top1_correct += int((raw_top1 == targets).sum().item())
            raw_top3_correct += int(
                raw_top3.eq(targets.unsqueeze(1)).any(dim=1).sum().item()
            )

            for row_index, (fen, target_index, _) in enumerate(batch):
                board = chess.Board(fen)
                raw_move = chess.Move.from_uci(
                    idx_to_move[str(int(raw_top1[row_index].item()))]
                )
                raw_legal += int(raw_move in board.legal_moves)

                legal_indices = [
                    move_to_idx[move.uci()]
                    for move in board.legal_moves
                    if move.uci() in move_to_idx
                ]
                if not legal_indices:
                    continue
                legal_tensor = torch.tensor(
                    legal_indices,
                    dtype=torch.long,
                    device=device,
                )
                top_k = min(3, len(legal_indices))
                best_positions = torch.topk(
                    scores[row_index, legal_tensor],
                    k=top_k,
                ).indices
                masked_predictions = legal_tensor[best_positions]
                masked_top1_correct += int(
                    int(masked_predictions[0].item()) == target_index
                )
                masked_top3_correct += int(
                    (masked_predictions == target_index).any().item()
                )

            total += len(batch)

    if total == 0:
        raise ValueError("No usable transfer-evaluation positions were found")

    return {
        "positions": total,
        "raw_top1_accuracy": raw_top1_correct / total,
        "raw_top3_accuracy": raw_top3_correct / total,
        "raw_legal_move_rate": raw_legal / total,
        "masked_top1_accuracy": masked_top1_correct / total,
        "masked_top3_accuracy": masked_top3_correct / total,
    }


def evaluate_transfer(
    checkpoint_path: Path,
    domain: str,
    input_path: Path,
    output_path: Path,
    *,
    batch_size: int = 256,
    max_games: int | None = None,
) -> dict[str, Any]:
    move_to_idx = load_move_vocab()
    with Path("data/processed/idx_to_move.json").open(
        "r", encoding="utf-8"
    ) as stream:
        idx_to_move = json.load(stream)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = load_checkpoint(
        checkpoint_path,
        device,
        num_moves=len(move_to_idx),
    )

    if domain == "games":
        samples = game_samples(input_path, max_games=max_games)
        target_definition = "recorded_human_move"
    elif domain == "puzzles":
        samples = puzzle_samples(input_path, move_to_idx)
        target_definition = "first_recorded_solution_move"
    else:
        raise ValueError("domain must be 'games' or 'puzzles'")

    metrics = evaluate_samples(
        model,
        samples,
        move_to_idx,
        idx_to_move,
        device,
        batch_size=batch_size,
    )
    result: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checkpoint_path": str(checkpoint_path),
        "approach": checkpoint_label(metadata),
        "domain": domain,
        "input_path": str(input_path),
        "target_definition": target_definition,
        "device": str(device),
        **metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"Approach: {result['approach']}")
    print(f"Transfer domain: {domain}")
    print(f"Positions: {result['positions']}")
    print(f"Masked top-1: {result['masked_top1_accuracy']:.4f}")
    print(f"Masked top-3: {result['masked_top3_accuracy']:.4f}")
    print(f"Saved transfer metrics to {output_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--domain", choices=["games", "puzzles"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-games", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    evaluate_transfer(
        checkpoint_path=arguments.checkpoint,
        domain=arguments.domain,
        input_path=arguments.input,
        output_path=arguments.output,
        batch_size=arguments.batch_size,
        max_games=arguments.max_games,
    )
