# Supervised Locked-Test Subgroup Analysis

Three frozen supervised CNN checkpoints were evaluated on the same 38,395 test positions. Values below are means across seeds. No subgroup result was used for tuning.

## Reproducible Phase Definition

- Opening: first 20 plies of each game.
- Endgame: positions after ply 20 with at most 13 total points of non-pawn, non-king material, using pawn=1, knight/bishop=3, rook=5, and queen=9.
- Middlegame: all remaining post-opening positions.

| Phase | Positions | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|---:|
| Opening | 10,000 | 42.96% | 71.98% | 83.19% |
| Middlegame | 23,660 | 21.32% | 40.75% | 51.64% |
| Endgame | 4,735 | 22.53% | 48.00% | 62.74% |

Opening positions are substantially easier for the CNN, consistent with repeated opening patterns contributing to overall move-prediction accuracy. This does not indicate leakage because complete games remain split-disjoint; it indicates that openings are intrinsically more standardized than later play.

## Mean Player Rating

| Mean rating | Positions | Top-1 |
|---|---:|---:|
| 2000–2199 | 25,565 | 27.08% |
| 2200–2399 | 9,089 | 27.43% |
| 2400+ | 3,741 | 26.53% |

The differences are small and non-monotonic. These results do not support a strong rating-effect claim within this already high-rated corpus.

## Time-Control Category

| Speed | Positions | Top-1 |
|---|---:|---:|
| Blitz | 34,632 | 27.05% |
| Rapid | 3,636 | 27.48% |
| Classical | 127 | 31.23% |

Blitz and rapid results are similar. The classical subset is too small for a reliable comparison and should be reported only descriptively.

## Target-Move Type

| Move type | Positions | Top-1 |
|---|---:|---:|
| Castling | 877 | 70.32% |
| Capture | 8,549 | 37.86% |
| Quiet | 27,227 | 23.52% |
| Promotion | 88 | 23.48% |
| Non-capture check | 1,654 | 7.90% |

Castling is highly predictable because it occurs in stereotyped positions. Non-capture checks are the clearest supervised failure category. Promotions have a small sample and correspondingly greater across-seed uncertainty.
