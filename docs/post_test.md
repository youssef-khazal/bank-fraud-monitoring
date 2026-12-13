# Analyses added after the test (14 Dec 2026)

Every number here is **post-test**: it comes from the same final models as the test (same data, settings, rounds
and seeds), re-scored by `scripts/post_test.py` (output `results/post_test.json`, `results/post_test/`). These
analyses check three readings of the test results (retraining, cost, P6 correlations) against fairer
comparisons, and add details the test did not measure. No committed prediction or verdict is changed; where a
reading changes, the report says so. The audit before publication is in [audit_2026-12.md](audit_2026-12.md).

## 1. Retraining compared at the same workload

The committed comparison gave the refitted model the same *month-6* alert share as the static model
(deviation 3). In month 7 the refitted model then flagged more applications than the static one, so part of its
TPR gain was extra alerts. Compared at the same *month-7* alert rate:

| Month 7 | Static TPR | Refit, as reported (alert rate) | Refit, same month-7 alert rate | Difference (95% interval) | Benchmark TPR month 7, static → refit |
|---|---|---|---|---|---|
| Base | 57.9% (6.07%) | 58.8% (6.22%) | 58.5% | +0.6 (-0.6 to +1.6) | 56.8% → 57.4% |
| V1 | 56.2% (6.67%) | 56.8% (6.50%) | 57.4% | +1.2 (-0.1 to +2.5) | 53.5% → 54.6% |
| V2 | 60.0% (7.00%) | 60.6% (7.05%) | 60.4% | +0.4 (-0.8 to +1.8) | 56.3% → 55.1% |
| V3 | 74.8% (5.42%) | 77.2% (6.13%) | 75.1% | +0.3 (-1.1 to +1.7) | 75.6% → 75.9% |
| V4 | 46.1% (6.08%) | 48.2% (6.76%) | 46.3% | +0.2 (-1.2 to +1.6) | 43.6% → 43.4% |
| V5 | 37.9% (6.36%) | 39.2% (7.30%) | 37.7% | **-0.2** (-1.4 to +1.1) | 35.8% → 34.3% |

At equal workload, one more month of labels changes nothing measurable on any version. The reported gains on V3
(+2.4), V4 (+2.0) and V5 (+1.3) came from the refitted model flagging 0.7-0.9 points more applications in month
7. P7 (Base, less than 3 points) held as committed and still holds (+0.6).

## 2. Cost at the same operating point

The committed cost table compares each model at its own month-5 threshold, and those thresholds drifted to
different FPRs on months 6-7 (LightGBM 5.92%, LR 4.77% on Base).

| Base, cost per 1,000 applications | FPR | TPR | 5x | 20x | 50x |
|---|---|---|---|---|---|
| LightGBM, own month-5 threshold (committed) | 5.92% | 58.0% | 87.9 | 176.3 | 353.3 |
| LR, own month-5 threshold (committed) | 4.77% | 50.0% | 82.2 | 187.5 | 398.2 |
| LightGBM moved to LR's FPR (4.77%) | 4.77% | 53.4% | **79.7** | **177.8** | **373.8** |

At the same FPR LightGBM is cheaper at all three ratios, on every version (V5 at 5x: 86.6 vs 88.1). LR looked
cheaper at 5x only because its threshold drifted to a lower FPR. Neither model should run at a 5% FPR budget when
a missed fraud costs 5 times a wrong refusal: choosing each model's cheapest threshold on month 5 gives, on months
6-7, 63.0 (LightGBM, FPR 1.2%) and 64.6 (LR, FPR 0.8%) at 5x; at 50x, 305.7 and 329.8 (FPR 14.6% and 12.3%).

## 3. Do the signals track the damage? Month by month

Spearman correlation between |TPR of a block − TPR of month 5| and each signal:

| Blocks | Input PSI | Input PSI without counts | Score PSI | Alert rate vs 5% | Alert rate vs month 5 |
|---|---|---|---|---|---|
| All 72 (committed P6) | 0.39 | 0.37 | 0.29 | 0.33 | 0.35 |
| Months 6-7 (48) | -0.04 | -0.10 | **-0.30** | -0.22 | -0.17 |
| Month 6 (24) | -0.15 | -0.24 | -0.12 | -0.48 | -0.30 |
| Month 7 (24) | -0.25 | -0.40 | -0.47 | +0.17 | +0.17 |

The positive values of the committed analysis come from the 24 month-5 blocks, which are part of the reference
month: their signals and their TPR change are near zero by construction. Once the data has moved (months 6-7), no
signal tracks the damage, and score drift runs the wrong way (Variant V has the lowest score PSI and the largest
loss). Input PSI's rank correlation with the month number is 0.94. The 72 blocks are not independent (4 random
splits of each version-month; Base, V1, V2 share one generator and V3-V5 another), so no p-values are given.

## 4. Why the failure is silent: arithmetic

In Variant V, only the frauds' two extra inputs change: mean `x1` among frauds is about 1.15-1.20 in months 0-5
and about 0 in months 6-7 (honest applications stay at 0). Frauds are about 1% of applications, so the overall
distribution of `x1`, `x2` barely moves. For the same reason the alert rate can move by at most prevalence × TPR
loss: 1.1% × 38.4 points ≈ 0.42 points, less than the normal drift of the fixed threshold (Base's alert rate
moved by 1.6 points in month 6). Score PSI is dominated by the 99% honest applications, whose scores do not
change. So any label-free signal is close to blind to this change at 1% prevalence: the result is expected, and
its size is what the project measures. Strictly, this is a change in how frauds look (P(x | fraud)), which
changes P(fraud | x); it is not "pure" concept drift, since the inputs' distribution moves slightly.

## 5. Fairness: both models, group sizes and fraud rates by version

| | Share aged 50+ (months 0-5) | Fraud rate 50+ / under 50 (months 0-5) | Same, months 6-7 | LightGBM ratio | LR ratio |
|---|---|---|---|---|---|
| Base | 18.8% | 2.21% / 0.75% | 2.93% / 1.10% | 0.31 | 0.29 |
| V1 | 11.1% | 1.13% / 1.01% | 1.56% / 1.38% | 0.82 | 0.60 |
| V2 | 50.6% | 1.70% / 0.34% | 2.32% / 0.46% | 0.14 | 0.15 |
| V3 | 50.6% | 1.12% / 1.09% | 1.11% / 1.08% | 0.19 | 0.52 |
| V4 | 50.6% | 1.83% / 0.36% | 1.11% / 1.08% | 0.15 | 0.16 |
| V5 | 50.6% | 1.12% / 1.09% | 1.11% / 1.09% | 0.19 | 0.50 |

Different fraud rates between groups go with unequal treatment (Base, V2, V4), but they are not the only route:
in V3 and V5 the fraud rates are equal, yet LightGBM wrongly flags older honest applicants about five times as
often (ratio 0.19), while LR is much fairer (about 0.5). There, the extra inputs `x1`, `x2` (built by the dataset
authors to separate fraud better in one group) carry the gap, and LightGBM uses them more. The mechanism was not
tested further. In V4 the fraud-rate gap of the training months disappears in the test months (1.11% vs 1.08%),
which also explains V4's TPR drop: the model learned that one group is about five times riskier.

## 6. Missing values and PSI

`metrics.psi` leaves missing values out. Share missing, Base, months 5 → 6 → 7: `prev_address_months_count`
82.6% → 75.2% → 65.3%; `intended_balcon_amount` 77.2% → 71.8% → 81.5%; `bank_months_count` 22.9% → 24.5% →
28.5% (similar on V5). These shifts are invisible to the input-drift signal as computed; they move the same way in
every version, so they cannot separate Variant V from Base either. Categories absent from month 5 are also
dropped by the categorical PSI.

## 7. Model seeds

Base LightGBM refitted with seeds 1, 2, 3 (seed 0 is the committed model): benchmark TPR 54.97%, 54.20%, 54.55%
(54.13%); operational FPR 6.06%, 6.05%, 6.05% (5.92%); operational TPR 58.5%, 58.2%, 58.1% (58.0%); fairness ratio
0.32, 0.32, 0.32 (0.31). The bootstrap intervals cover only the sampling of test applications, not the model's
seed; P1-P4 would get the same verdicts with any of these seeds.

## 8. Other details

- **Blocks are not weeks.** The 4 blocks of a month are random splits, so "the first block of month 6" has no
  time meaning; the drop is present in every block of months 6 and 7. The figure now draws the blocks as dots.
- **Largest block alert rate** in months 6-7: Base 7.36%, V5 6.50% (the committed table showed the overall
  months 6-7 rates, 6.65% and 6.30%, under a "largest value" heading).
- **`velocity_4w` stays within its usual range** (about 2,800-7,000 every month); its bulk moves down: the median
  falls from 4,267 in month 5 to 3,122 in month 7, and 89.7% of month-7 values are below month 5's 10th
  percentile, so most of the new data falls into one PSI slice.
- **P5 was nearly certain to hold once reworded.** `velocity_4w` dominates the largest input PSI of every version
  (4.13-4.27), so its second clause was expected to hold for any version; the informative comparison is the one
  without the trending counts (0.22 vs 0.25), reported but not predicted. The dry run that prompted the rewording
  was run in the working shell and not saved.
