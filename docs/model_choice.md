# Model choice, fixed before the test months (13 Dec 2026)

All numbers: fit on months 0-3, scored on month 4 (validation), from `scripts/validate.py`
(`results/validation.jsonl`). The test months 6-7 had not been opened.

## Base, settings compared
| Model | Settings | Rounds | TPR at 5% FPR | AUC | FPR ratio (age 50+) |
|---|---|---|---|---|---|
| LR | standardised numeric + missing indicators, one-hot categories, C = 1 | - | 53.2% | 0.899 | 0.27 |
| LGBM c1 | 63 leaves, learning rate 0.05 | 140 | 55.4% | 0.909 | 0.30 |
| **LGBM c2 (chosen)** | **31 leaves**, learning rate 0.05 | 237 | **56.4%** | **0.912** | 0.28 |
| LGBM c3 | 127 leaves, 200 min. samples per leaf | 101 | 56.5% | 0.908 | 0.29 |
| LGBM c4 | c1 + fraud weight 10 | 142 | 54.0% | 0.904 | 0.29 |
| LGBM c5 | c1 + learning rate 0.02 | 552 | 56.3% | 0.912 | 0.29 |

Month 4 has about 1,300 frauds, so a TPR difference of 1 point is within the noise: c2, c3 and c5 are tied.
c2 is chosen because it ties for the best AUC (which uses the whole score ranking, so it is less noisy
than one point of the curve) and is simpler and faster than c5. Other settings: 80% row and column
subsampling, L2 penalty 1, minimum 100 samples per leaf, seed 0 (`src/fraud/models.py`).

## Rounds per version (c2, early stopping on month 4)
| Version | Rounds | Validation TPR at 5% FPR | AUC | FPR ratio (age 50+) |
|---|---|---|---|---|
| Base | 237 | 56.4% | 0.912 | 0.28 |
| V1 | 386 | 52.9% | 0.899 | 0.77 |
| V2 | 245 | 55.7% | 0.911 | 0.12 |
| V3 | 435 | 75.8% | 0.959 | 0.21 |
| V4 | 229 | 55.6% | 0.911 | 0.12 |
| V5 | 449 | 75.3% | 0.957 | 0.19 |

For the tests every final model is refitted on months 0-4 with its version's number of rounds; LR keeps
its settings. Seen on validation (predictions unchanged): LR is about 3 points behind LGBM on Base, less than
the 5 points of prediction P2.
