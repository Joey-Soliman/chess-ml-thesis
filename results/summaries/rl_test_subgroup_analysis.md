# RL Locked-Test Subgroup and Paired-Seed Analysis

This analysis uses the existing per-puzzle results from the three paired DQN and Double DQN seeds. Metrics are calculated within each seed and summarized across seeds; the 2,500 common test puzzles are not treated as independent model replications.

## Paired Algorithm Difference

Double DQN minus DQN solve-rate differences were 0.00, 0.08, and 0.84 percentage points for seeds 42, 7, and 123. The mean difference was 0.31 percentage points with a descriptive 95% paired t interval from -0.85 to 1.46 percentage points. With only three seeds, this interval is low-power, but it clearly does not support a claim of a reliable Double DQN advantage.

The corresponding mean paired differences were 0.08 percentage points for first-move accuracy and 0.18 percentage points for decision accuracy. Their descriptive intervals also crossed zero. The appropriate conclusion remains that the algorithms performed similarly under the tested configuration.

## Puzzle Rating

| Rating | Puzzles | DQN solve rate | Double DQN solve rate |
|---|---:|---:|---:|
| Below 1200 | 897 | 21.63% | 22.15% |
| 1200–1599 | 599 | 4.56% | 4.79% |
| 1600–1999 | 519 | 1.73% | 1.73% |
| 2000+ | 485 | 0.76% | 1.10% |

Both algorithms declined sharply as puzzle rating increased. This is a much larger and more consistent pattern than the small difference between DQN and Double DQN.

## Solution Length

| Recorded solution length | Puzzles | DQN solve rate | Double DQN solve rate |
|---|---:|---:|---:|
| 3 plies | 1,632 | 13.50% | 13.91% |
| 5 plies | 654 | 1.73% | 1.99% |
| 7+ plies | 214 | 1.09% | 0.78% |

Complete-puzzle success fell substantially for longer tactical lines. First-move accuracy remained higher than complete solve rate, showing that agents often identified the first tactical move but failed at a later decision. This supports reporting complete solve rate as the primary RL metric rather than first-move accuracy alone.

All values are descriptive results from the already locked test evaluation. No subgroup was used to select or tune a model.
