import csv
import json

import chess

from rl_environment import MultiStepPuzzleEnv, OneMovePuzzleEnv


def build_environment_files(tmp_path):
    """Create one two-decision puzzle and the smallest useful move vocabulary."""

    board = chess.Board()
    board.push_uci("e2e4")
    player_fen = board.fen()

    puzzle_path = tmp_path / "puzzles.csv"
    with puzzle_path.open("w", newline="", encoding="utf-8") as puzzle_file:
        writer = csv.DictWriter(
            puzzle_file,
            fieldnames=["puzzle_id", "fen", "solution_move", "solution_moves"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "puzzle_id": "two-step",
                "fen": player_fen,
                "solution_move": "e7e5",
                "solution_moves": "e7e5 g1f3 b8c6",
            }
        )

    moves = ["e7e5", "e7e6", "b8c6"]
    move_to_idx = {move: index for index, move in enumerate(moves)}
    idx_to_move = {str(index): move for move, index in move_to_idx.items()}

    move_to_idx_path = tmp_path / "move_to_idx.json"
    idx_to_move_path = tmp_path / "idx_to_move.json"
    move_to_idx_path.write_text(json.dumps(move_to_idx), encoding="utf-8")
    idx_to_move_path.write_text(json.dumps(idx_to_move), encoding="utf-8")

    return puzzle_path, move_to_idx_path, idx_to_move_path, move_to_idx


def make_env(tmp_path, environment_class=MultiStepPuzzleEnv, **kwargs):
    puzzle_path, move_to_idx_path, idx_to_move_path, move_to_idx = (
        build_environment_files(tmp_path)
    )
    environment = environment_class(
        puzzle_csv=puzzle_path,
        move_to_idx_path=move_to_idx_path,
        idx_to_move_path=idx_to_move_path,
        **kwargs,
    )
    return environment, move_to_idx


def test_correct_move_advances_to_next_solver_decision(tmp_path):
    env, move_to_idx = make_env(tmp_path)
    _, initial_fen, legal_actions = env.reset(puzzle_index=0)

    assert move_to_idx["e7e5"] in legal_actions

    next_state, reward, done, info = env.step(move_to_idx["e7e5"])

    assert done is False
    assert reward == 0.2
    assert info["correct"] is True
    assert info["opponent_move"] == "g1f3"
    assert next_state is not None

    _, next_fen, next_legal_actions = next_state
    expected_board = chess.Board(initial_fen)
    expected_board.push_uci("e7e5")
    expected_board.push_uci("g1f3")

    assert next_fen == expected_board.fen()
    assert move_to_idx["b8c6"] in next_legal_actions


def test_completing_full_line_ends_episode_as_solved(tmp_path):
    env, move_to_idx = make_env(tmp_path)
    env.reset(puzzle_index=0)
    env.step(move_to_idx["e7e5"])

    next_state, reward, done, info = env.step(move_to_idx["b8c6"])

    assert next_state is None
    assert reward == 1.0
    assert done is True
    assert info["correct"] is True
    assert info["solved"] is True
    assert info["agent_moves_completed"] == 2


def test_wrong_legal_move_ends_episode_with_penalty(tmp_path):
    env, move_to_idx = make_env(tmp_path)
    env.reset(puzzle_index=0)

    next_state, reward, done, info = env.step(move_to_idx["e7e6"])

    assert next_state is None
    assert reward == -0.25
    assert done is True
    assert info["legal"] is True
    assert info["correct"] is False
    assert info["solved"] is False


def test_one_move_baseline_stops_after_first_correct_decision(tmp_path):
    env, move_to_idx = make_env(tmp_path, environment_class=OneMovePuzzleEnv)
    env.reset(puzzle_index=0)

    next_state, reward, done, info = env.step(move_to_idx["e7e5"])

    assert next_state is None
    assert reward == 1.0
    assert done is True
    assert info["correct"] is True
    assert info["truncated"] is True
