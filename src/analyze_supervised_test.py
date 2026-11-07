"""Analyze frozen supervised CNN predictions by interpretable subgroups.

The script evaluates the three already-selected checkpoints together on the
locked game test split. It reports legal-masked top-1/3/5 accuracy by game
phase, mean player rating, time-control category, and target-move type. These
groups are descriptive and were not used for tuning.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from board_encoder import PIECE_VALUES, board_to_tensor
from dataset import load_move_vocab
from filter_pgn import classify_speed, safe_int
from model import ChessCNN


TEST_PGN = Path(
    "data/splits/supervised_exclude_bullet_coordinated_seed42/test.pgn"
)
OUTPUT = Path("results/summaries/supervised_test_subgroups.json")
RUN_TEMPLATE = (
    "results/runs/supervised_cnn_exclude_bullet_allplies_"
    "lr3e4_wd1e4_seed{seed}/best.pt"
)
SEEDS = (42, 7, 123)
BATCH_SIZE = 128


@dataclass(frozen=True)
class TestPosition:
    fen: str
    target_uci: str
    phase: str
    rating_group: str
    speed: str
    move_type: str


def game_phase(board: chess.Board, ply_index: int) -> str:
    """Classify phase using a stated, reproducible material/ply heuristic."""

    if ply_index < 20:
        return "opening (plies 1-20)"
    non_pawn_material = sum(
        PIECE_VALUES[piece.piece_type]
        for piece in board.piece_map().values()
        if piece.piece_type not in (chess.PAWN, chess.KING)
    )
    if non_pawn_material <= 13:
        return "endgame (non-pawn material <=13)"
    return "middlegame"


def rating_group(white_elo: int, black_elo: int) -> str:
    mean_rating = (white_elo + black_elo) / 2
    if mean_rating < 2200:
        return "2000-2199"
    if mean_rating < 2400:
        return "2200-2399"
    return "2400+"


def move_type(board: chess.Board, move: chess.Move) -> str:
    if move.promotion:
        return "promotion"
    if board.is_castling(move):
        return "castling"
    if board.is_capture(move):
        return "capture"
    board_after = board.copy(stack=False)
    board_after.push(move)
    if board_after.is_check():
        return "non-capture check"
    return "quiet"


def load_positions() -> list[TestPosition]:
    positions: list[TestPosition] = []
    with TEST_PGN.open("r", encoding="utf-8", errors="ignore") as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            board = game.board()
            white_elo = safe_int(game.headers.get("WhiteElo"))
            black_elo = safe_int(game.headers.get("BlackElo"))
            speed = classify_speed(game.headers)
            ratings = rating_group(white_elo, black_elo)
            for ply_index, move in enumerate(game.mainline_moves()):
                positions.append(
                    TestPosition(
                        fen=board.fen(),
                        target_uci=move.uci(),
                        phase=game_phase(board, ply_index),
                        rating_group=ratings,
                        speed=speed,
                        move_type=move_type(board, move),
                    )
                )
                board.push(move)
    return positions


def evaluate_seed(
    seed: int,
    positions: list[TestPosition],
    move_to_idx: dict[str, int],
) -> dict[str, dict[str, dict[str, float | int]]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(RUN_TEMPLATE.format(seed=seed), map_location=device)
    model = ChessCNN(num_moves=len(move_to_idx)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    groups: dict[str, dict[str, list[int]]] = {
        dimension: defaultdict(lambda: [0, 0, 0, 0])
        for dimension in ("phase", "rating_group", "speed", "move_type")
    }

    with torch.inference_mode():
        for start in range(0, len(positions), BATCH_SIZE):
            batch = positions[start : start + BATCH_SIZE]
            states = torch.tensor(
                np.stack([board_to_tensor(chess.Board(item.fen)) for item in batch]),
                dtype=torch.float32,
                device=device,
            )
            logits = model(states)
            for row_index, item in enumerate(batch):
                board = chess.Board(item.fen)
                legal_indices = [move_to_idx[move.uci()] for move in board.legal_moves]
                legal_tensor = torch.tensor(legal_indices, device=device)
                top_count = min(5, len(legal_indices))
                ranked = legal_tensor[
                    torch.topk(logits[row_index, legal_tensor], k=top_count).indices
                ].tolist()
                target = move_to_idx[item.target_uci]
                outcomes = (
                    1,
                    int(target == ranked[0]),
                    int(target in ranked[: min(3, len(ranked))]),
                    int(target in ranked),
                )
                for dimension in groups:
                    label = getattr(item, dimension)
                    groups[dimension][label] = [
                        old + new
                        for old, new in zip(groups[dimension][label], outcomes)
                    ]

    return {
        dimension: {
            label: {
                "positions": values[0],
                "masked_top1_accuracy": values[1] / values[0],
                "masked_top3_accuracy": values[2] / values[0],
                "masked_top5_accuracy": values[3] / values[0],
            }
            for label, values in labels.items()
        }
        for dimension, labels in groups.items()
    }


def summarize_seeds(
    per_seed: dict[int, dict[str, dict[str, dict[str, float | int]]]]
) -> dict[str, object]:
    result: dict[str, object] = {}
    for dimension in per_seed[SEEDS[0]]:
        result[dimension] = {}
        for label in per_seed[SEEDS[0]][dimension]:
            label_result: dict[str, object] = {
                "positions": per_seed[SEEDS[0]][dimension][label]["positions"]
            }
            for metric in (
                "masked_top1_accuracy",
                "masked_top3_accuracy",
                "masked_top5_accuracy",
            ):
                values = [
                    float(per_seed[seed][dimension][label][metric]) for seed in SEEDS
                ]
                label_result[metric] = {
                    "mean": statistics.mean(values),
                    "sample_sd": statistics.stdev(values),
                }
            result[dimension][label] = label_result
    return result


def main() -> None:
    positions = load_positions()
    move_to_idx = load_move_vocab()
    per_seed = {
        seed: evaluate_seed(seed, positions, move_to_idx) for seed in SEEDS
    }
    result = {
        "test_pgn": str(TEST_PGN),
        "positions": len(positions),
        "seeds": list(SEEDS),
        "phase_definition": (
            "opening=first 20 plies; thereafter endgame when total non-pawn, "
            "non-king material <=13 points; all other positions=middlegame"
        ),
        "summary_across_seeds": summarize_seeds(per_seed),
        "per_seed": per_seed,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved supervised subgroup analysis to {OUTPUT}")


if __name__ == "__main__":
    main()
