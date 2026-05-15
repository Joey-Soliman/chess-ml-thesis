# src/evaluate_rl.py

import csv
import json
from datetime import datetime
from pathlib import Path

import torch

from model import ChessCNN
from rl_environment import OneMovePuzzleEnv


MODEL_PATH = "models/rl_dqn_masked_25k_epsdecay99985_shaped_best.pt"

VAL_PUZZLES = "data/puzzles/val_puzzles.csv"

LOG_PATH = "results/logs/rl_evaluation_results.csv"


def load_num_moves():
    with open("data/processed/move_to_idx.json", "r") as f:
        move_to_idx = json.load(f)
    return len(move_to_idx)


def select_best_legal_action(model, state, legal_action_indices, device):
    model.eval()

    with torch.no_grad():
        state = state.unsqueeze(0).to(device)
        q_values = model(state).squeeze(0)

        legal_indices_tensor = torch.tensor(
            legal_action_indices,
            dtype=torch.long,
            device=device,
        )

        legal_q_values = q_values[legal_indices_tensor]
        best_legal_position = torch.argmax(legal_q_values).item()

        action_idx = legal_indices_tensor[best_legal_position].item()

    return action_idx


def save_eval_results(results):
    Path("results/logs").mkdir(parents=True, exist_ok=True)

    file_exists = Path(LOG_PATH).exists()

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        fieldnames = [
            "timestamp",
            "model_path",
            "episodes",
            "avg_reward",
            "correct_rate",
            "legal_rate",
            "illegal_rate",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(results)


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    num_moves = load_num_moves()

    model = ChessCNN(num_moves=num_moves).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    env = OneMovePuzzleEnv(
        puzzle_csv=VAL_PUZZLES,
        use_reward_shaping=True,
    )
    
    total_reward = 0.0
    correct_count = 0
    legal_count = 0
    illegal_count = 0

    total_positions = len(env.puzzles)

    print(f"Evaluating all {total_positions} validation puzzles...")

    for puzzle in env.puzzles:
        env.current = puzzle

        state, fen, legal_action_indices = env.reset()

        action = select_best_legal_action(
            model=model,
            state=state,
            legal_action_indices=legal_action_indices,
            device=device,
        )

        _, reward, done, info = env.step(action)

        total_reward += reward

        if info["correct"]:
            correct_count += 1

        if info["legal"]:
            legal_count += 1
        else:
            illegal_count += 1

    avg_reward = total_reward / total_positions
    correct_rate = correct_count / total_positions
    legal_rate = legal_count / total_positions
    illegal_rate = illegal_count / total_positions

    results = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": MODEL_PATH,
        "episodes": total_positions,
        "avg_reward": round(avg_reward, 4),
        "correct_rate": round(correct_rate, 4),
        "legal_rate": round(legal_rate, 4),
        "illegal_rate": round(illegal_rate, 4),
    }

    save_eval_results(results)

    print("\nEvaluation Results")
    print("------------------")
    print(f"Positions:      {total_positions}")
    print(f"Avg Reward:     {avg_reward:.4f}")
    print(f"Correct Rate:   {correct_rate:.4f}")
    print(f"Legal Rate:     {legal_rate:.4f}")
    print(f"Illegal Rate:   {illegal_rate:.4f}")

    print(f"\nSaved results to {LOG_PATH}")


if __name__ == "__main__":
    evaluate()