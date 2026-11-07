import chess

from prepare_puzzles import reservoir_sample, transform_puzzle


def make_row(puzzle_id="example", moves="e2e4 e7e5 g1f3 b8c6"):
    """Return a minimal row shaped like the official Lichess puzzle CSV."""

    return {
        "PuzzleId": puzzle_id,
        "FEN": chess.STARTING_FEN,
        "Moves": moves,
        "Rating": "1500",
        "RatingDeviation": "75",
        "Popularity": "90",
        "NbPlays": "100",
        "Themes": "opening",
        "GameUrl": "https://lichess.org/example",
        "OpeningTags": "Example_Opening",
    }


def test_transform_applies_setup_move_and_offsets_solution():
    puzzle = transform_puzzle(make_row())

    assert puzzle is not None

    expected_board = chess.Board()
    expected_board.push_uci("e2e4")

    # The saved state is after the setup move, and the learning target is the
    # next move—not the setup move that the preliminary pipeline used.
    assert puzzle["source_fen"] == chess.STARTING_FEN
    assert puzzle["setup_move"] == "e2e4"
    assert puzzle["fen"] == expected_board.fen()
    assert puzzle["solution_move"] == "e7e5"
    assert puzzle["solution_moves"] == "e7e5 g1f3 b8c6"
    assert puzzle["solution_plies"] == "3"


def test_transform_rejects_short_or_illegal_lines():
    assert transform_puzzle(make_row(moves="e2e4")) is None
    assert transform_puzzle(make_row(moves="e2e5 e7e5")) is None


def test_reservoir_sample_is_deterministic_for_a_fixed_seed():
    rows = [make_row(puzzle_id=f"puzzle-{index}") for index in range(20)]

    first_sample, first_scanned, first_valid = reservoir_sample(
        iter(rows), sample_size=5, seed=42
    )
    second_sample, second_scanned, second_valid = reservoir_sample(
        iter(rows), sample_size=5, seed=42
    )

    assert [row["puzzle_id"] for row in first_sample] == [
        row["puzzle_id"] for row in second_sample
    ]
    assert first_scanned == second_scanned == 20
    assert first_valid == second_valid == 20
    assert len(first_sample) == 5
