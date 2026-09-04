# Preliminary Results Archive (through 2026-05-14)

This archive preserves the supervised and reinforcement-learning logs that existed before the September 2026 repository audit. The files have not been edited. They document development history but must not be presented as final thesis evidence.

The associated checkpoint files remain in `models/` under their original names.

## Supervised results

The supervised logs cover dataset scaling from 100 to 2,000 games and experiments involving a larger CNN, dropout, side-to-move, castling rights, and material planes.

Known limitations:

- Games were flattened into move samples before the random train/validation split. Positions from the same game could therefore occur in both sets.
- No independent test set was used.
- Most random sources were not seeded.
- Only final checkpoints were saved by the current training script.
- The best documented result was the side-to-move v5 run: 20.16% validation top-1 accuracy and 37.27% top-3 accuracy.
- The documented 84.29% legality rate belongs to v7, not necessarily the best-accuracy model.
- A v8 checkpoint exists without a corresponding result log, so its results and exact provenance are unknown.

## Reinforcement-learning results

The RL logs cover one-move puzzle experiments, legal-action masking, larger training sets, epsilon decay, validation checkpointing, and reward shaping.

Known limitations:

- Puzzle preparation used the first Lichess move as the solution. The FEN actually precedes an opponent setup move; the first move should be applied and the second move should begin the solution.
- The environment was one-step and is more accurately described as a contextual bandit than conventional multi-step DQN.
- `evaluate_rl.py` attempted to iterate through every puzzle but called `reset()`, replacing each selected puzzle with a random one.
- Periodic validation sampled with replacement and was not deterministic.
- Legal masking forced the measured legality rate to 100%, making it incomparable with unmasked supervised legality.
- No independent test set or multi-seed aggregation was used.

## Interpretation rule

These artifacts may support statements about implementation progress and lessons learned. Their numerical results should be labelled `preliminary` and should be replaced by corrected, reproducible experiments before thesis conclusions are drawn.
