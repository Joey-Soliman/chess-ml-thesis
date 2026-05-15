# src/train_rl.py

import csv
import json
from datetime import datetime
from pathlib import Path

import torch

from rl_environment import OneMovePuzzleEnv
from rl_agent import DQNAgent


EXPERIMENT_NAME = "rl_dqn_masked_25k_epsdecay99985_shaped"

TRAIN_PUZZLES = "data/puzzles/train_puzzles.csv"
VAL_PUZZLES = "data/puzzles/val_puzzles.csv"

NUM_EPISODES = 25000
BATCH_SIZE = 64
VALIDATE_EVERY = 500
NUM_VAL_EPISODES = 1000

EPSILON_DECAY = 0.99985

TRAIN_LOG_PATH = f"results/logs/{EXPERIMENT_NAME}_train_log.txt"
VAL_LOG_PATH = f"results/logs/{EXPERIMENT_NAME}_val_log.csv"

LATEST_MODEL_PATH = f"models/{EXPERIMENT_NAME}_latest.pt"
BEST_MODEL_PATH = f"models/{EXPERIMENT_NAME}_best.pt"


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

        return legal_indices_tensor[best_legal_position].item()


def run_validation(agent, val_env, device):
    total_reward = 0.0
    correct_count = 0
    legal_count = 0
    illegal_count = 0

    for _ in range(NUM_VAL_EPISODES):
        state, fen, legal_action_indices = val_env.reset()

        action = select_best_legal_action(
            model=agent.policy_net,
            state=state,
            legal_action_indices=legal_action_indices,
            device=device,
        )

        _, reward, done, info = val_env.step(action)

        total_reward += reward

        if info["correct"]:
            correct_count += 1

        if info["legal"]:
            legal_count += 1
        else:
            illegal_count += 1

    avg_reward = total_reward / NUM_VAL_EPISODES
    correct_rate = correct_count / NUM_VAL_EPISODES
    legal_rate = legal_count / NUM_VAL_EPISODES
    illegal_rate = illegal_count / NUM_VAL_EPISODES

    return avg_reward, correct_rate, legal_rate, illegal_rate


def append_validation_log(row):
    Path("results/logs").mkdir(parents=True, exist_ok=True)

    file_exists = Path(VAL_LOG_PATH).exists()

    with open(VAL_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        fieldnames = [
            "timestamp",
            "episode",
            "avg_reward",
            "correct_rate",
            "legal_rate",
            "illegal_rate",
            "epsilon",
            "best_so_far",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def train():
    Path("models").mkdir(exist_ok=True)
    Path("results/logs").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_env = OneMovePuzzleEnv(
        puzzle_csv=TRAIN_PUZZLES,
        use_reward_shaping=True,
    )

    val_env = OneMovePuzzleEnv(
        puzzle_csv=VAL_PUZZLES,
        use_reward_shaping=True,
    )

    num_moves = load_num_moves()

    agent = DQNAgent(
        num_moves=num_moves,
        device=device,
        epsilon_decay=EPSILON_DECAY,
    )

    total_reward = 0.0
    correct_count = 0
    legal_count = 0
    illegal_count = 0

    best_val_correct = -1.0

    with open(TRAIN_LOG_PATH, "w", encoding="utf-8") as train_log:
        for episode in range(1, NUM_EPISODES + 1):
            state, fen, legal_action_indices = train_env.reset()

            action = agent.select_action(state, legal_action_indices)

            _, reward, done, info = train_env.step(action)

            agent.replay_buffer.push(state, action, reward)
            loss = agent.optimize(batch_size=BATCH_SIZE)

            total_reward += reward

            if info["correct"]:
                correct_count += 1

            if info["legal"]:
                legal_count += 1
            else:
                illegal_count += 1

            if episode % 100 == 0:
                avg_reward = total_reward / 100
                correct_rate = correct_count / 100
                legal_rate = legal_count / 100
                illegal_rate = illegal_count / 100
                loss_value = loss if loss is not None else 0.0

                message = (
                    f"Episode {episode} | "
                    f"Train Avg Reward: {avg_reward:.4f} | "
                    f"Train Correct: {correct_rate:.4f} | "
                    f"Train Legal: {legal_rate:.4f} | "
                    f"Train Illegal: {illegal_rate:.4f} | "
                    f"Epsilon: {agent.epsilon:.4f} | "
                    f"Loss: {loss_value:.4f}"
                )

                print(message)
                train_log.write(message + "\n")

                total_reward = 0.0
                correct_count = 0
                legal_count = 0
                illegal_count = 0

            if episode % VALIDATE_EVERY == 0:
                val_avg_reward, val_correct, val_legal, val_illegal = run_validation(
                    agent=agent,
                    val_env=val_env,
                    device=device,
                )

                is_best = val_correct > best_val_correct

                if is_best:
                    best_val_correct = val_correct
                    torch.save(agent.policy_net.state_dict(), BEST_MODEL_PATH)

                append_validation_log({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "episode": episode,
                    "avg_reward": round(val_avg_reward, 4),
                    "correct_rate": round(val_correct, 4),
                    "legal_rate": round(val_legal, 4),
                    "illegal_rate": round(val_illegal, 4),
                    "epsilon": round(agent.epsilon, 4),
                    "best_so_far": is_best,
                })

                print(
                    f"VALIDATION @ Episode {episode} | "
                    f"Avg Reward: {val_avg_reward:.4f} | "
                    f"Correct: {val_correct:.4f} | "
                    f"Legal: {val_legal:.4f} | "
                    f"Illegal: {val_illegal:.4f} | "
                    f"Best: {best_val_correct:.4f}"
                )

    torch.save(agent.policy_net.state_dict(), LATEST_MODEL_PATH)

    print(f"\nSaved latest model to {LATEST_MODEL_PATH}")
    print(f"Saved best validation model to {BEST_MODEL_PATH}")
    print(f"Saved training log to {TRAIN_LOG_PATH}")
    print(f"Saved validation log to {VAL_LOG_PATH}")


if __name__ == "__main__":
    train()