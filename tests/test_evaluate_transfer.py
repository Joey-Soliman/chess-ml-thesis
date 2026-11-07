"""Tests for the shared supervised/RL transfer evaluator."""

from __future__ import annotations

import csv

import chess
import torch

from evaluate_transfer import checkpoint_label, evaluate_samples, puzzle_samples
from summarize_final_results import aggregate


class FixedScoreModel(torch.nn.Module):
    """Return the same ranked move scores for every position in a batch."""

    def __init__(self, scores: list[float]) -> None:
        super().__init__()
        self.register_buffer("scores", torch.tensor(scores, dtype=torch.float32))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.scores.unsqueeze(0).repeat(states.shape[0], 1)


def test_checkpoint_label_accepts_supervised_and_rl_metadata():
    assert checkpoint_label({"approach": "supervised_cnn"}) == "supervised_cnn"
    assert checkpoint_label({"algorithm": "double_dqn"}) == "double_dqn"
    assert checkpoint_label({}) == "unknown"


def test_puzzle_samples_uses_agent_fen_and_first_solution_move(tmp_path):
    puzzle_path = tmp_path / "puzzles.csv"
    with puzzle_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["puzzle_id", "fen", "solution_move"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "puzzle_id": "valid",
                "fen": chess.STARTING_FEN,
                "solution_move": "e2e4",
            }
        )
        # This row is ignored because its target is outside the shared move
        # vocabulary, making comparison across approaches impossible.
        writer.writerow(
            {
                "puzzle_id": "unknown-target",
                "fen": chess.STARTING_FEN,
                "solution_move": "d2d4",
            }
        )

    samples = list(puzzle_samples(puzzle_path, {"e2e4": 1}))

    assert samples == [(chess.STARTING_FEN, 1, "valid")]


def test_evaluate_samples_reports_raw_and_legal_masked_agreement():
    # Index 0 is illegal in the starting position and receives the highest raw
    # score. Legal masking must therefore promote the correct e2e4 prediction.
    model = FixedScoreModel([3.0, 2.0, 1.0])
    samples = [(chess.STARTING_FEN, 1, "sample")]
    move_to_idx = {"a1a8": 0, "e2e4": 1, "d2d4": 2}
    idx_to_move = {"0": "a1a8", "1": "e2e4", "2": "d2d4"}

    metrics = evaluate_samples(
        model,
        samples,
        move_to_idx,
        idx_to_move,
        torch.device("cpu"),
        batch_size=1,
    )

    assert metrics["positions"] == 1
    assert metrics["raw_top1_accuracy"] == 0.0
    assert metrics["raw_legal_move_rate"] == 0.0
    assert metrics["masked_top1_accuracy"] == 1.0
    assert metrics["masked_top3_accuracy"] == 1.0


def test_final_summary_uses_sample_standard_deviation():
    result_mean, result_sd = aggregate([1.0, 2.0, 3.0])

    assert result_mean == 2.0
    assert result_sd == 1.0
