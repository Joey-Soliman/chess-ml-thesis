"""Tests for stable, interpretable RL subgroup definitions."""

from analyze_rl_test_results import length_bin, rating_bin


def test_rating_bins_cover_boundaries():
    assert rating_bin(1199) == "<1200"
    assert rating_bin(1200) == "1200-1599"
    assert rating_bin(1599) == "1200-1599"
    assert rating_bin(1600) == "1600-1999"
    assert rating_bin(2000) == "2000+"


def test_solution_length_bins_cover_multistep_puzzles():
    assert length_bin(3) == "3 plies"
    assert length_bin(5) == "5 plies"
    assert length_bin(7) == "7+ plies"
