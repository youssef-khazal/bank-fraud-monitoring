# Test results (months 6-7), run once on 13 Dec 2026

Plan, deviations and model choice committed first (commit `60fb9a7`); `scripts/run_test.py` refuses to run
otherwise. Raw output: `results/test/<version>.json`, `results/test/blocks_<version>.csv`,
`results/test/summary.json`. Models fitted on months 0-4, threshold set on month 5 at 5% FPR.

**Note (14 Dec 2026):** the numbers below are unchanged. Analyses added after the test refine three readings
(retraining, cost, P6 correlations) and a few labels were made precise; see [post_test.md](post_test.md).
Verdicts are unchanged.

## Scores by version (LightGBM unless stated)
| Version | Fraud rate (test) | TPR month 5 | TPR months 6-7 (operational) | FPR months 6-7 | Benchmark TPR at 5% FPR | LR benchmark | FPR ratio age 50+ |
|---|---|---|---|---|---|---|---|
| Base | 1.40% | 54.0% | 58.0% | 5.9% | 54.1% | 50.9% | 0.31 |
| V1 | 1.40% | 52.9% | 55.5% | 6.1% | 52.0% | 46.9% | 0.82 |
| V2 | 1.40% | 55.1% | 59.5% | 6.2% | 55.2% | 52.7% | 0.14 |
| V3 | 1.10% | 76.7% | 77.1% | 5.5% | 75.9% | 64.4% | 0.19 |
| V4 | 1.10% | 54.4% | 47.5% | 6.0% | 43.3% | 41.1% | 0.15 |
| **V5** | 1.10% | **76.2%** | **37.8%** | 6.0% | 35.1% | 32.5% | 0.19 |

## Predictions
| | Prediction | Result | Held? |
|---|---|---|---|
| P1 | Base LGBM catches 45-65% of frauds (benchmark) | 54.1% | Yes |
| P2 | LGBM at least 5 points above LR (benchmark, Base) | 3.3 points (95% interval 2.1 to 4.7) | **No** |
| P3 | Operational FPR on months 6-7 between 3.5% and 6.5% (Base) | 5.9% (5.8 to 6.0) | Yes |
| P4 | Predictive equality below 0.5 (Base) | 0.31: 14.06% of honest applicants aged 50+ flagged vs 4.35% of the others | Yes |
| P5 | Variant V's TPR change at least 3 points larger than Base's, with input PSI within 25% of Base's | V5 -38.4 points vs Base +4.0; input PSI 4.18 vs 4.26 | Yes |
| P6 | Score drift tracks the TPR change better than input drift (Spearman, 72 blocks) | score 0.29, input 0.39, alert rate 0.33 | **No** |
| P7 | Monthly refitting changes month-7 TPR by less than 3 points (Base) | +0.8 points (-0.4 to +2.0) | Yes |

## Main finding: a silent failure
On Variant V the model caught 76% of frauds in month 5 and 38% in months 6-7, a loss of half its frauds, present
in every random block of months 6 and 7. None of the signals available without labels showed anything different from the
base data, where nothing went wrong:

| Months 6-7 | Base (no problem) | Variant V (model failing) |
|---|---|---|
| Input drift (largest PSI, largest block) | 4.26 | 4.18 |
| Input drift without the 4 trending counts | 0.25 | 0.22 |
| Score drift (PSI of the model's scores, largest block) | 0.020 | 0.007 |
| Alert rate, overall (largest block) | 6.65% (7.36%) | 6.30% (6.50%) |

Only the labels revealed it, and they arrive about a month late. Refitting at the start of month 7 with the
labels then available (months 0-5) did not help: +1.3 points (interval 0.0 to +2.5) at the same month-6 alert
share, and -0.2 at the same month-7 alert rate (post-test; the +1.3 came from extra alerts). Those months still
carry the pattern that disappeared. The variant was built by the dataset authors to have exactly this
kind of change; whether real fraud changes this way is outside what this data can show.

## Other observations
- **The threshold set in advance flags more than planned.** Set for 5% FPR on month 5, it gave 6.5% in
  month 6 and 5.3% in month 7 on Base (5.5-6.2% over both months, depending on the version).
- **Fairness.** Honest applicants aged 50 or more are wrongly flagged about three times as often as younger
  ones on Base (14.06% vs 4.35%).
- **LGBM vs LR.** LGBM is better on every version, by 2-11 points (largest on V3). With a missed fraud
  costing 5 times a wrongly refused applicant, LR's fixed threshold looked cheaper (82 vs 88 per 1,000
  applications); at 20x and 50x LGBM's was (176 vs 188, 353 vs 398). Post-test: this came from the two
  thresholds drifting to different FPRs (LR 4.77%, LGBM 5.92%); at the same FPR LGBM is cheaper at all three.
- **Explanations (SHAP, Base, 20,000 test applications).** Largest average contributions: device
  operating system, whether the home phone number is valid, housing status, months at previous address,
  having other cards.
- **Score drift was lower on Variant V than on Base**: the model's scores kept the same shape while their
  meaning changed.
