# Supervised Baseline Comparison

The baselines use the frozen coordinated non-bullet game split. The global move-frequency baseline was fitted only on the 308,592 training targets and then legal-action masked at evaluation. The random-legal result is the exact expected accuracy of uniformly ranking the legal moves, so it contains no Monte Carlo noise.

## Locked Test Results (38,395 positions)

| Approach | Masked top-1 | Masked top-3 | Masked top-5 |
|---|---:|---:|---:|
| Expected random legal | 5.76% | 15.37% | 23.13% |
| Training move frequency | 10.60% | 23.30% | 32.74% |
| Supervised CNN, three-seed mean | 27.11% | 49.78% | 61.22% |
| Supervised CNN, sample SD | 0.24 pp | 0.10 pp | 0.10 pp |

The CNN exceeds the frequency baseline by 16.51 percentage points at top-1, 26.47 points at top-3, and 28.47 points at top-5. This supports the interpretation that the network learned position-dependent structure rather than merely reproducing the global popularity of common chess moves.

Top-5 was computed after the configuration and checkpoints were already frozen. It is an additional descriptive metric and was not used for model selection.
