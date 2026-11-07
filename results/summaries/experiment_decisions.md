# Experiment Decision Log

This log records decisions that affect the thesis methodology or interpretation. Raw run artifacts remain under `results/runs/`; this file preserves the rationale needed to explain the experiments in the manuscript.

## 2026-10-08: Corrected puzzle interpretation and multi-step RL environment

- The Lichess source FEN represents the position before the opponent's setup move.
- Preprocessing applies `Moves[0]` to construct the solver's starting position.
- `Moves[1]` is the solver's first target move, and the remaining moves are retained as the complete alternating solution line.
- A wrong agent move terminates the episode because the recorded solution no longer supplies a valid opponent continuation.
- After a correct non-final agent move, the environment automatically plays the recorded opponent reply and returns the next solver decision state.
- The primary RL condition uses a `+0.2` reward for a correct non-final decision, `+1.0` for completing the line, `-0.25` for a wrong legal move, and `-1.0` for an illegal move. Tactical bonuses for captures and checks are disabled in the unshaped condition.
- Limitation: only the recorded Lichess move is accepted. An alternative engine-equivalent move is counted as incorrect.

## 2026-10-08: Data selection and split policy

- The full local Lichess archive was streamed and 5,939,980 valid puzzle rows were examined.
- A seeded reservoir sample of 25,000 puzzles was selected across the full archive; the project is not training on all approximately six million puzzles.
- Deduplicated puzzle splits contain 20,000 training, 2,500 validation, and 2,500 test puzzles.
- The test split remains untouched until the RL configuration and checkpoint-selection rule are frozen.
- Supervised-learning data contains 5,000 complete games split by game into 4,000 training, 500 validation, and 500 test games.
- The primary supervised condition includes bullet games and all eligible plies. Excluding bullet and skipping the first 10 plies remain optional controlled ablations.

## 2026-10-08: Three primary approaches

1. CNN trained by supervised behavioral cloning on human moves.
2. CNN trained with standard DQN on multi-step Lichess puzzles.
3. The same CNN trained with Double DQN on the same puzzle environment.

PPO is optional future work rather than a required primary approach.

## 2026-10-08: Paired-seed RL comparison

- DQN and Double DQN are compared with paired seeds 42, 7, and 123.
- Within each pair, the data, CNN architecture, episode budget, exploration schedule, replay settings, target-update interval, validation set, and seed are matched.
- The algorithms can follow different trajectories after initialization because they compute temporal-difference targets differently.
- Final comparisons report the mean and sample standard deviation across the three selected validation checkpoints.

## 2026-10-08: Promote 25,000-episode runs to pilot status

- Standard DQN achieved a validation puzzle-solve rate of `0.0690 +/- 0.0030` across three seeds.
- Double DQN achieved `0.0627 +/- 0.0067` across three seeds.
- The observed difference is small and does not by itself establish that DQN is generally superior.
- Best checkpoints occurred near the 25,000-episode boundary, suggesting that the training budget may have truncated learning.
- With 20,000 training puzzles, 25,000 episodes provide only 1.25 puzzle encounters per puzzle on average.
- These runs are preserved as pilot results and will not be overwritten.

## 2026-10-08: Increase the primary RL budget to 100,000 episodes

- Both algorithms will be trained for 100,000 episodes with paired seeds 42, 7, and 123.
- Puzzles are sampled with replacement from the unchanged pool of 20,000 unique training puzzles. This corresponds to five encounters per puzzle on average, although individual counts vary.
- All training settings remain matched to the pilot. Validation remains every 500 episodes so checkpoint-selection granularity is also unchanged.
- One DQN seed-42 launch using validation every 2,000 episodes was interrupted near episode 1,200 and excluded before any comparison. The run was restarted from scratch with the intended every-500 schedule.
- No final test evaluation will occur until the 100,000-episode validation results are reviewed and the configuration is frozen.

## 2026-10-08: Freeze the primary RL budget at 100,000 episodes

- All six paired 100,000-episode runs completed successfully.
- Standard DQN achieved a selected validation puzzle-solve rate of `0.1093 +/- 0.0055` across three seeds.
- Double DQN achieved `0.1100 +/- 0.0056` across three seeds.
- The solve-rate difference is `0.0007` (0.07 percentage points), which is much smaller than the across-seed variation; the approaches should be described as effectively tied on this validation metric.
- Double DQN produced higher mean first-move accuracy (`0.2240` versus `0.2123`) and higher mean decision accuracy (`0.2466` versus `0.2400`).
- Mean solve rate improved from the 60,000-80,000 window to the 80,000-100,000 window, but only modestly: DQN increased from `0.0982` to `0.1014`, and Double DQN increased from `0.0943` to `0.1016`.
- Because improvement was diminishing, one DQN seed peaked at episode 76,500, and six additional 200,000-episode runs would substantially increase computation, 100,000 episodes is frozen as the primary budget.
- Increasing the number of puzzles remains a separate future data-size experiment. It should scale the episode budget proportionally so added diversity does not reduce puzzle exposure below the current average of five encounters per training puzzle.
- The next stage is checkpoint-locked evaluation on the untouched puzzle test set, followed by the planned cross-evaluation.

## 2026-10-08: Locked RL puzzle-test evaluation

- After freezing the 100,000-episode configuration and selecting one checkpoint per run using validation solve rate, all six checkpoints were evaluated once on the untouched set of 2,500 test puzzles.
- Standard DQN achieved a test puzzle-solve rate of `0.0936 +/- 0.0030` across three seeds.
- Double DQN achieved `0.0967 +/- 0.0024` across three seeds.
- Standard DQN first-move accuracy was `0.2041 +/- 0.0027`, and Double DQN first-move accuracy was `0.2049 +/- 0.0052`.
- Standard DQN decision accuracy was `0.2216 +/- 0.0043`, and Double DQN decision accuracy was `0.2234 +/- 0.0049`.
- Both approaches maintained a legal-move rate of `1.0` because action selection was masked to legal moves.
- Double DQN was numerically higher on the three primary accuracy metrics, but the solve-rate difference was only `0.0031` (0.31 percentage points) and should not be described as a decisive advantage without a formal paired uncertainty analysis.
- Test results are final descriptive measurements and will not be used for further tuning.

## 2026-10-08: Staged ablation and optimization protocol

- Cross-evaluation is deferred until each approach has completed its native-domain validation experiments and its final configuration is selected.
- Experiments use a staged design to avoid an unnecessarily large factorial grid.
- Supervised screening uses seed 42 and changes one factor at a time from the repaired baseline: Adam learning rate (`0.001` versus `0.0003`), retention versus exclusion of the first 10 plies, and inclusion versus exclusion of bullet games.
- Bullet exclusion uses a separately sampled 5,000-game corpus with the same eligibility rules, sampling windows, seed, and game-level 80/10/10 split. It is a data ablation, not an optimizer change.
- Only changes supported by validation performance will be combined. The selected supervised configuration will then be repeated with seeds 7 and 123 before its test and cross-evaluation.
- RL screening retains the completed 25,000-versus-100,000 episode-budget experiment and adds reward shaping and a limited learning-rate comparison. DQN versus Double DQN remains the algorithm comparison.
- RL ablations will be selected using validation results. The already viewed native RL test results will not be used to choose ablation settings or hyperparameters.
- Primary selection metrics are legal-masked top-1 accuracy for supervised learning and complete-puzzle solve rate for reinforcement learning.

## 2026-10-09: Supervised screening results and coordinated policy splits

- Reducing Adam's learning rate from `0.001` to `0.0003` increased seed-42 legal-masked top-1 validation accuracy from `0.2673` to `0.2705`; the lower-rate checkpoint also improved masked top-3 accuracy from `0.4842` to `0.4945`.
- The initial skip-10 aggregate (`0.2393`) was not directly comparable with the all-plies aggregate because the evaluation subsets differed in difficulty.
- On the exact same post-opening validation positions, the all-plies model scored `0.2384` and the skip-10 model scored `0.2393`. The `0.0009` difference is treated as negligible for a single-seed screen, so skip-10 is not promoted.
- Independently splitting the inclusive and non-bullet corpora placed 171 non-bullet training games in the inclusive validation set and 209 in its test set. The resulting `0.3434` cross-policy score is invalid and excluded from all conclusions.
- Split coordination was added so shared games inherit the established inclusive assignment. The corrected non-bullet corpus contains 1,984 shared games with zero cross-split mismatches and retains exact 4,000/500/500 counts.
- With coordinated splits, the non-bullet model scored `0.2632` on its native validation set versus `0.2569` for the inclusive-trained model on those same positions. On the inclusive validation set, the non-bullet model scored `0.2674` versus `0.2673` for the inclusive-trained model.
- Bullet exclusion therefore showed a modest non-bullet-domain benefit without an observed broader-validation penalty. The next justified combination is non-bullet data, all plies, and learning rate `0.0003`.

## 2026-10-09: Supervised candidate selected; replication paused for reporting

- Combining coordinated non-bullet data with learning rate `0.0003` produced masked top-1 accuracy of `0.2634` on non-bullet validation positions and `0.2704` on the broader inclusive validation set.
- Adding Adam weight decay of `0.0001` improved those results to `0.2695` and `0.2742`, respectively, and increased inclusive masked top-3 accuracy to `0.5006`.
- The selected supervised candidate therefore uses coordinated non-bullet data, all plies, learning rate `0.0003`, weight decay `0.0001`, and batch size 64.
- A seed-7 replication was intentionally interrupted before writing any epoch metrics or checkpoints so work could pivot to the thesis draft and progress presentation. Its configuration file is not a result. Seed-7 and seed-123 replications remain pending and will be restarted from scratch.

## 2026-11-06: Supervised replication and locked test completed

- The selected supervised configuration was restarted from scratch for seeds 7 and 123 and completed for all ten planned epochs.
- Best checkpoints were chosen independently within each seed using legal-masked top-1 accuracy on the fixed 500-game non-bullet validation partition.
- Validation masked top-1 accuracy was `0.2694`, `0.2669`, and `0.2668` for seeds 42, 7, and 123, respectively.
- After the configuration and checkpoint rule were frozen, all three checkpoints were evaluated once on the untouched 500-game test partition containing 38,395 positions.
- Test masked top-1 accuracy was `0.2711 +/- 0.0024`; masked top-3 accuracy was `0.4978 +/- 0.0010`; and raw top-prediction legality was `0.9055 +/- 0.0024` (mean plus or minus sample standard deviation across three seeds).
- The close seed-level results support treating the selected supervised configuration as stable under the tested random initializations.
- Test results are final descriptive measurements and will not be used for further tuning.

## 2026-11-06: Cross-domain transfer evaluation completed

- Cross-evaluation uses the same 4,208-action vocabulary and 13-plane encoder for all approaches, but it does not replace native evaluation.
- The three supervised checkpoints were evaluated on the 2,500 held-out puzzle starting positions. Their legal-masked agreement with the first recorded solution move was `0.1284 +/- 0.0017` for top-1 and `0.2856 +/- 0.0061` for top-3.
- The three DQN checkpoints were evaluated on 38,395 held-out human-game positions. Their legal-masked agreement with the recorded human move was `0.0730 +/- 0.0017` for top-1 and `0.1812 +/- 0.0004` for top-3.
- The three Double DQN checkpoints scored `0.0723 +/- 0.0014` masked top-1 and `0.1785 +/- 0.0014` masked top-3 on the same game positions.
- Unmasked RL argmax predictions were almost always illegal on game positions; this is consistent with RL training always applying a legal-action mask and shows that the networks did not learn legality in their unrestricted output ranking.
- Transfer results are interpreted as domain shift: the supervised CNN transfers better to puzzle move agreement than the puzzle-trained agents transfer to human move agreement, but the two directions use different target distributions and must not be collapsed into a single strength ranking.

## 2026-11-06: Final scope freeze for the completed thesis project

- The three primary approaches are the supervised CNN, DQN, and Double DQN. Their corrected native evaluations, three-seed replications, locked tests, and cross-domain transfer evaluations are complete.
- The earlier plan for additional reward-shaping and RL learning-rate ablations is moved to future work. Reopening hyperparameter selection after viewing the locked RL test would weaken the clean test protocol and is unnecessary for answering the primary comparison questions.
- PPO, engine analysis, gameplay tournaments, a larger puzzle corpus, and longer episode budgets remain possible extensions rather than requirements for the completed project.
- The final manuscript will distinguish native-task evidence from transfer evidence and will not claim statistical superiority from the small DQN versus Double DQN differences.

## 2026-11-06: State-representation and action-vocabulary audit

- The frozen coordinated supervised splits and all multi-step puzzle splits were replayed, covering 444,534 decision positions and 13,190,398 legal-move instances.
- The shared 4,208-class vocabulary covered every target and every legal move in all six splits. Covered targets included castling, en passant, promotions, and rare underpromotions; no vocabulary change or retraining is required.
- The 13-plane neural observation contains piece placement and side to move but omits castling rights and the en-passant square. Legal masks and transitions remain based on full FEN state and are therefore correct.
- Seven unique encoded observations in the supervised training split had different legal-action sets because of hidden en-passant availability. No action-changing observation collision was found within the supervised validation set, supervised test set, or any puzzle split.
- The representation is documented as partially observable. Given the sparse observed ambiguity and the absence of action-changing collisions in locked evaluation data, adding new input planes after test evaluation is not justified. Full-rule-state planes are retained as a future controlled representation ablation.

## 2026-11-06: Supervised baselines and top-5 metric

- Two transparent baselines were evaluated on the frozen coordinated game splits. The expected random-legal baseline chooses uniformly among legal moves; the move-frequency baseline ranks legal moves by counts fitted only on the supervised training split.
- On 38,395 locked test positions, expected random-legal accuracy was `0.0576`, `0.1537`, and `0.2313` at top-1, top-3, and top-5.
- The legal-masked training-frequency baseline achieved `0.1060`, `0.2330`, and `0.3274` at top-1, top-3, and top-5.
- The frozen supervised CNN checkpoints achieved mean accuracy of `0.2711 +/- 0.0024`, `0.4978 +/- 0.0010`, and `0.6122 +/- 0.0010` at top-1, top-3, and top-5 across three seeds.
- Top-5 was added only as a post-freeze descriptive metric. It was not used for configuration or checkpoint selection.
- The CNN's large margin over the move-frequency baseline supports position-dependent learning rather than simple reproduction of globally common moves.

## 2026-11-06: RL paired-seed and failure-pattern analysis

- Double DQN minus DQN solve-rate differences were `0.0000`, `0.0008`, and `0.0084` for paired seeds 42, 7, and 123. The mean difference was `0.0031`; a descriptive 95% paired t interval was `[-0.0085, 0.0146]`.
- With only three seeds, the uncertainty estimate is low-power, but it does not support a reliable algorithm advantage. First-move and decision-accuracy paired intervals also crossed zero.
- Mean solve rate declined sharply with puzzle rating. For DQN it fell from `0.2163` below rating 1200 to `0.0076` at rating 2000+, while Double DQN fell from `0.2215` to `0.0110`.
- Mean solve rate also declined with solution length. DQN scored `0.1350`, `0.0173`, and `0.0109` for 3-ply, 5-ply, and 7+-ply groups; Double DQN scored `0.1391`, `0.0199`, and `0.0078`.
- First-move accuracy remained well above full solve rate on longer puzzles, indicating that later tactical decisions are a major failure point. Complete-puzzle solve rate remains the primary RL metric.
- These are post-freeze descriptive analyses of locked results and were not used for model selection.

## 2026-11-06: Computational efficiency and supervised subgroup analysis

- All three approaches use the same 6,434,928-parameter CNN architecture with 24.55 MiB of float32 parameters. Algorithm differences concern the training objective and target calculation, not deployed network capacity.
- On the NVIDIA GeForce RTX 4070 Laptop GPU, local CUDA forward-pass latency was approximately `0.306 ms` for one position and `0.444 ms` for a batch of 64. These hardware-specific measurements exclude preprocessing and legal-action masking.
- On the locked game test set, supervised top-1 accuracy was `0.4296` for the first 20 plies, `0.2132` in middlegame positions, and `0.2253` in endgames defined by at most 13 points of total non-pawn material after ply 20.
- The strong opening result shows that standardized opening play is an important component of overall accuracy. Complete-game split disjointness prevents trajectory leakage, but it does not remove naturally repeated opening patterns.
- Top-1 accuracy was similar across mean-rating groups (`0.2653` to `0.2743`) and between blitz (`0.2705`) and rapid (`0.2748`). Only 127 classical positions were available, so no strong classical comparison is made.
- By target type, top-1 accuracy was highest for castling (`0.7032`) and captures (`0.3786`), and lowest for non-capture checks (`0.0790`). Promotions had only 88 examples and are interpreted cautiously.
- All subgroup and benchmark results are post-freeze descriptive analyses and did not influence model selection.

