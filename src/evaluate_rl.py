"""Deterministically evaluate a trained DQN/Double-DQN checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from model import ChessCNN
from rl_environment import MultiStepPuzzleEnv


def load_num_moves() -> int:
    with Path("data/processed/move_to_idx.json").open(
        "r", encoding="utf-8"
    ) as move_file:
        return len(json.load(move_file))


def load_checkpoint(
    checkpoint_path: Path, device: torch.device
) -> tuple[ChessCNN, dict[str, Any]]:
    """Load a new self-describing checkpoint or a legacy raw state dictionary."""

    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    metadata: dict[str, Any]

    if isinstance(saved, dict) and "model_state_dict" in saved:
        state_dict = saved["model_state_dict"]
        metadata = {
            key: value for key, value in saved.items() if key != "model_state_dict"
        }
    else:
        state_dict = saved
        metadata = {"algorithm": "legacy_unknown", "config": {}}

    model = ChessCNN(num_moves=load_num_moves()).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def select_best_legal_action(
    model: ChessCNN,
    state: torch.Tensor,
    legal_action_indices: list[int],
    device: torch.device,
) -> int:
    if not legal_action_indices:
        raise ValueError("No vocabulary-covered legal moves are available")

    with torch.no_grad():
        q_values = model(state.unsqueeze(0).to(device)).squeeze(0)
        legal_tensor = torch.tensor(
            legal_action_indices,
            dtype=torch.long,
            device=device,
        )
        best_position = torch.argmax(q_values[legal_tensor]).item()
        return legal_tensor[best_position].item()


def evaluate(
    checkpoint_path: Path,
    puzzle_csv: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate every usable puzzle once in stable CSV order."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint_metadata = load_checkpoint(checkpoint_path, device)

    config = checkpoint_metadata.get("config") or {}
    environment = MultiStepPuzzleEnv(
        puzzle_csv=puzzle_csv,
        seed=int(config.get("seed", 42)),
        use_reward_shaping=bool(config.get("reward_shaping", False)),
    )

    if output_dir is None:
        output_dir = checkpoint_path.parent / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    per_puzzle_path = output_dir / "per_puzzle_metrics.csv"
    aggregate_path = output_dir / "aggregate_metrics.json"

    total_reward = 0.0
    total_decisions = 0
    correct_decisions = 0
    legal_decisions = 0
    first_move_correct = 0
    solved_puzzles = 0

    with per_puzzle_path.open("w", newline="", encoding="utf-8") as output_file:
        fieldnames = [
            "puzzle_id",
            "rating",
            "solution_plies",
            "decisions",
            "correct_decisions",
            "first_move_correct",
            "solved",
            "total_reward",
        ]
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for puzzle_index, puzzle in enumerate(environment.puzzles):
            state, _, legal_actions = environment.reset(puzzle_index=puzzle_index)
            puzzle_reward = 0.0
            puzzle_decisions = 0
            puzzle_correct = 0
            puzzle_first_correct = False
            solved = False

            while True:
                action = select_best_legal_action(
                    model,
                    state,
                    legal_actions,
                    device,
                )
                next_observation, reward, done, info = environment.step(action)

                puzzle_decisions += 1
                puzzle_correct += int(info["correct"])
                legal_decisions += int(info["legal"])
                if puzzle_decisions == 1:
                    puzzle_first_correct = bool(info["correct"])
                puzzle_reward += reward

                if done:
                    solved = bool(info["solved"])
                    break

                if next_observation is None:
                    raise RuntimeError("Nonterminal environment step returned no state")
                state, _, legal_actions = next_observation

            total_reward += puzzle_reward
            total_decisions += puzzle_decisions
            correct_decisions += puzzle_correct
            first_move_correct += int(puzzle_first_correct)
            solved_puzzles += int(solved)

            writer.writerow(
                {
                    "puzzle_id": puzzle.get("puzzle_id", ""),
                    "rating": puzzle.get("rating", ""),
                    "solution_plies": len(puzzle["solution_moves"]),
                    "decisions": puzzle_decisions,
                    "correct_decisions": puzzle_correct,
                    "first_move_correct": int(puzzle_first_correct),
                    "solved": int(solved),
                    "total_reward": puzzle_reward,
                }
            )

    puzzle_count = len(environment.puzzles)
    results: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checkpoint_path": str(checkpoint_path),
        "puzzle_csv": str(puzzle_csv),
        "algorithm": checkpoint_metadata.get("algorithm", "unknown"),
        "device": str(device),
        "puzzles": puzzle_count,
        "rejected_puzzles": environment.rejected_count,
        "total_decisions": total_decisions,
        "avg_puzzle_reward": total_reward / puzzle_count,
        "puzzle_solve_rate": solved_puzzles / puzzle_count,
        "first_move_accuracy": first_move_correct / puzzle_count,
        "decision_accuracy": correct_decisions / total_decisions,
        "legal_move_rate": legal_decisions / total_decisions,
        "avg_decisions": total_decisions / puzzle_count,
    }
    aggregate_path.write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Algorithm: {results['algorithm']}")
    print(f"Evaluated puzzles: {puzzle_count}")
    print(f"Puzzle solve rate: {results['puzzle_solve_rate']:.4f}")
    print(f"First-move accuracy: {results['first_move_accuracy']:.4f}")
    print(f"Decision accuracy: {results['decision_accuracy']:.4f}")
    print(f"Saved evaluation artifacts to {output_dir}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--puzzles",
        type=Path,
        default=Path("data/puzzles/test_puzzles.csv"),
    )
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    evaluate(
        checkpoint_path=arguments.checkpoint,
        puzzle_csv=arguments.puzzles,
        output_dir=arguments.output_dir,
    )
