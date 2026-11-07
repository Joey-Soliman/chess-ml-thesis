"""Train standard DQN or Double DQN on multi-step Lichess puzzles."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from rl_agent import DQNAgent
from rl_environment import MultiStepPuzzleEnv


@dataclass(frozen=True)
class TrainingConfig:
    algorithm: str = "dqn"
    train_puzzles: str = "data/puzzles/train_puzzles.csv"
    val_puzzles: str = "data/puzzles/val_puzzles.csv"
    episodes: int = 25_000
    batch_size: int = 64
    validate_every: int = 500
    validation_puzzles: int = 1_000
    target_update_every: int = 500
    learning_rate: float = 0.001
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.99985
    replay_capacity: int = 50_000
    seed: int = 42
    reward_shaping: bool = False
    run_name: str | None = None


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiment runs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_num_moves() -> int:
    with Path("data/processed/move_to_idx.json").open(
        "r", encoding="utf-8"
    ) as move_file:
        return len(json.load(move_file))


def append_csv(path: Path, fieldnames: list[str], row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_validation(
    agent: DQNAgent,
    environment: MultiStepPuzzleEnv,
    puzzle_count: int,
) -> dict[str, float | int]:
    """Evaluate a fixed prefix of the deterministically ordered validation set."""

    evaluated = min(puzzle_count, len(environment.puzzles))
    total_reward = 0.0
    total_decisions = 0
    correct_decisions = 0
    legal_decisions = 0
    first_move_correct = 0
    solved_puzzles = 0

    for puzzle_index in range(evaluated):
        state, _, legal_actions = environment.reset(puzzle_index=puzzle_index)
        puzzle_reward = 0.0
        first_decision = True

        while True:
            action = agent.select_action(state, legal_actions, explore=False)
            next_observation, reward, done, info = environment.step(action)

            total_decisions += 1
            legal_decisions += int(info["legal"])
            correct_decisions += int(info["correct"])
            if first_decision:
                first_move_correct += int(info["correct"])
                first_decision = False
            puzzle_reward += reward

            if done:
                solved_puzzles += int(info["solved"])
                break

            if next_observation is None:
                raise RuntimeError("Nonterminal environment step returned no state")
            state, _, legal_actions = next_observation

        total_reward += puzzle_reward

    return {
        "puzzles": evaluated,
        "avg_puzzle_reward": total_reward / evaluated,
        "puzzle_solve_rate": solved_puzzles / evaluated,
        "first_move_accuracy": first_move_correct / evaluated,
        "decision_accuracy": correct_decisions / total_decisions,
        "legal_move_rate": legal_decisions / total_decisions,
        "avg_decisions": total_decisions / evaluated,
    }


def save_checkpoint(
    path: Path,
    agent: DQNAgent,
    config: TrainingConfig,
    episode: int,
    validation_metrics: dict[str, float | int] | None,
) -> None:
    """Save weights together with the information needed to interpret them."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": agent.policy_net.state_dict(),
            "target_state_dict": agent.target_net.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "episode": episode,
            "epsilon": agent.epsilon,
            "algorithm": config.algorithm,
            "config": asdict(config),
            "validation_metrics": validation_metrics,
        },
        path,
    )


def train(config: TrainingConfig) -> Path:
    if config.algorithm not in {"dqn", "double_dqn"}:
        raise ValueError("algorithm must be 'dqn' or 'double_dqn'")

    set_global_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shaping_label = "shaped" if config.reward_shaping else "unshaped"
    default_run_name = (
        f"{config.algorithm}_multistep_{shaping_label}_seed{config.seed}"
    )
    run_name = config.run_name or default_run_name
    run_dir = Path("results/runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")

    train_env = MultiStepPuzzleEnv(
        puzzle_csv=config.train_puzzles,
        seed=config.seed,
        use_reward_shaping=config.reward_shaping,
    )
    val_env = MultiStepPuzzleEnv(
        puzzle_csv=config.val_puzzles,
        seed=config.seed + 1,
        use_reward_shaping=config.reward_shaping,
    )

    agent = DQNAgent(
        num_moves=load_num_moves(),
        device=device,
        lr=config.learning_rate,
        gamma=config.gamma,
        epsilon_start=config.epsilon_start,
        epsilon_end=config.epsilon_end,
        epsilon_decay=config.epsilon_decay,
        replay_capacity=config.replay_capacity,
        double_dqn=config.algorithm == "double_dqn",
        seed=config.seed,
    )

    print(f"Run: {run_name}")
    print(f"Algorithm: {config.algorithm}")
    print(f"Device: {device}")
    print(
        f"Usable puzzles: {len(train_env.puzzles)} train, "
        f"{len(val_env.puzzles)} validation"
    )

    training_log_path = run_dir / "training_metrics.csv"
    validation_log_path = run_dir / "validation_metrics.csv"
    latest_path = run_dir / "latest.pt"
    best_path = run_dir / "best.pt"

    training_fields = [
        "timestamp",
        "episode",
        "environment_steps",
        "avg_puzzle_reward",
        "puzzle_solve_rate",
        "first_move_accuracy",
        "decision_accuracy",
        "epsilon",
        "loss",
    ]
    validation_fields = [
        "timestamp",
        "episode",
        "puzzles",
        "avg_puzzle_reward",
        "puzzle_solve_rate",
        "first_move_accuracy",
        "decision_accuracy",
        "legal_move_rate",
        "avg_decisions",
        "epsilon",
        "best_so_far",
    ]

    global_step = 0
    best_solve_rate = -1.0
    window_reward = 0.0
    window_solved = 0
    window_first_correct = 0
    window_decisions = 0
    window_correct_decisions = 0
    window_losses: list[float] = []

    for episode in range(1, config.episodes + 1):
        state, _, legal_actions = train_env.reset()
        episode_reward = 0.0
        first_decision = True

        while True:
            action = agent.select_action(state, legal_actions, explore=True)
            next_observation, reward, done, info = train_env.step(action)

            next_state = None
            next_legal_actions: list[int] = []
            if next_observation is not None:
                next_state, _, next_legal_actions = next_observation

            agent.replay_buffer.push(
                state,
                action,
                reward,
                next_state,
                done,
                next_legal_actions,
            )
            loss = agent.optimize(batch_size=config.batch_size)
            if loss is not None:
                window_losses.append(loss)

            global_step += 1
            if global_step % config.target_update_every == 0:
                agent.update_target_network()

            episode_reward += reward
            window_decisions += 1
            window_correct_decisions += int(info["correct"])
            if first_decision:
                window_first_correct += int(info["correct"])
                first_decision = False

            if done:
                window_solved += int(info["solved"])
                break

            if next_observation is None:
                raise RuntimeError("Nonterminal environment step returned no state")
            state = next_state
            legal_actions = next_legal_actions

        window_reward += episode_reward

        if episode % 100 == 0 or episode == config.episodes:
            episodes_in_window = 100 if episode % 100 == 0 else episode % 100
            mean_loss = (
                sum(window_losses) / len(window_losses) if window_losses else 0.0
            )
            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "episode": episode,
                "environment_steps": global_step,
                "avg_puzzle_reward": window_reward / episodes_in_window,
                "puzzle_solve_rate": window_solved / episodes_in_window,
                "first_move_accuracy": window_first_correct / episodes_in_window,
                "decision_accuracy": window_correct_decisions / window_decisions,
                "epsilon": agent.epsilon,
                "loss": mean_loss,
            }
            append_csv(training_log_path, training_fields, row)
            print(
                f"Episode {episode}/{config.episodes} | "
                f"solve={row['puzzle_solve_rate']:.3f} | "
                f"first={row['first_move_accuracy']:.3f} | "
                f"reward={row['avg_puzzle_reward']:.3f} | "
                f"epsilon={agent.epsilon:.3f} | loss={mean_loss:.4f}"
            )

            window_reward = 0.0
            window_solved = 0
            window_first_correct = 0
            window_decisions = 0
            window_correct_decisions = 0
            window_losses = []

        if episode % config.validate_every == 0 or episode == config.episodes:
            metrics = run_validation(
                agent,
                val_env,
                puzzle_count=config.validation_puzzles,
            )
            is_best = metrics["puzzle_solve_rate"] > best_solve_rate
            if is_best:
                best_solve_rate = float(metrics["puzzle_solve_rate"])
                save_checkpoint(best_path, agent, config, episode, metrics)

            validation_row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "episode": episode,
                **metrics,
                "epsilon": agent.epsilon,
                "best_so_far": is_best,
            }
            append_csv(validation_log_path, validation_fields, validation_row)
            print(
                f"Validation | solve={metrics['puzzle_solve_rate']:.3f} | "
                f"first={metrics['first_move_accuracy']:.3f} | "
                f"decisions={metrics['decision_accuracy']:.3f}"
            )

    save_checkpoint(latest_path, agent, config, config.episodes, metrics)
    print(f"Saved run artifacts to {run_dir}")
    return run_dir


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["dqn", "double_dqn"], default="dqn")
    parser.add_argument("--train-puzzles", default=TrainingConfig.train_puzzles)
    parser.add_argument("--val-puzzles", default=TrainingConfig.val_puzzles)
    parser.add_argument("--episodes", type=int, default=TrainingConfig.episodes)
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument("--validate-every", type=int, default=TrainingConfig.validate_every)
    parser.add_argument(
        "--validation-puzzles", type=int, default=TrainingConfig.validation_puzzles
    )
    parser.add_argument(
        "--target-update-every", type=int, default=TrainingConfig.target_update_every
    )
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--gamma", type=float, default=TrainingConfig.gamma)
    parser.add_argument("--epsilon-start", type=float, default=TrainingConfig.epsilon_start)
    parser.add_argument("--epsilon-end", type=float, default=TrainingConfig.epsilon_end)
    parser.add_argument("--epsilon-decay", type=float, default=TrainingConfig.epsilon_decay)
    parser.add_argument("--replay-capacity", type=int, default=TrainingConfig.replay_capacity)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--reward-shaping", action="store_true")
    parser.add_argument("--run-name")
    return TrainingConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
