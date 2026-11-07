# Experiment Summaries

This directory contains the final cross-run evidence generated from immutable
run directories. Reported `sample_sd` columns use the sample standard deviation
across seeds 42, 7, and 123.

## Native-domain results

- `supervised_final_test_seed_results.csv`: each supervised checkpoint on the
  locked 500-game test split.
- `supervised_final_test_summary.csv`: three-seed supervised mean and sample
  standard deviation.
- `rl_100k_final_test_summary.csv`: DQN and Double DQN results on the locked
  2,500-puzzle test split.
- `rl_100k_validation_summary.csv`: selected 100,000-episode validation results.
- `rl_25k_validation_summary.csv`: the earlier 25,000-episode pilot results.

## Cross-domain transfer

- `transfer_evaluation_seed_results.csv`: supervised checkpoints on puzzle
  starting positions and RL checkpoints on human-game positions.
- `transfer_evaluation_summary.csv`: three-seed transfer means and sample
  standard deviations.

Native supervised accuracy and RL puzzle solve rate measure different targets
and should not be combined into one ranking. Transfer values are also reported
by direction because games-to-puzzles and puzzles-to-games use different target
distributions.

The rationale for configuration selection, locked-test access, and scope freeze
is recorded in `experiment_decisions.md`.
