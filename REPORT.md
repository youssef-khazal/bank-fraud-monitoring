# A bank-account fraud model run as in production: performance, fairness, and what label-free monitoring sees

## Summary

Feedzai's Bank Account Fraud suite (BAF; Jesus et al., NeurIPS 2022) contains six synthetic versions of one
million bank account applications over eight months: a base version and five variants, each with a known kind of
bias or change. Most work on it trains on months 0-5 and reports the true positive rate (TPR) at 5% false
positive rate (FPR) on months 6-7, with the threshold set on the test months themselves. This project runs the
same models the way a bank would: train on months 0-4, fix the threshold on month 5 (the last labelled month),
apply it unchanged to months 6-7, and compare the three signals a bank can compute before fraud labels arrive
(input drift, score drift, alert rate) with what actually happened. Plan, predictions, model choice and every
deviation were committed to git before the test months were opened, and the test script refuses to run
otherwise. Analyses run after the test, on the same models, are labelled **post-test** below and detailed in
[docs/post_test.md](docs/post_test.md); no committed prediction or verdict was changed. The project was audited
before publication ([docs/audit_2026-12.md](docs/audit_2026-12.md)); rebuilding the models from the data
reproduced every test number.

1. **Performance (Base).** LightGBM catches **54.1%** of frauds at 5% FPR (benchmark score), against **50.9%**
   for logistic regression: a gap of **3.3 points** (95% interval 2.1 to 4.7), smaller than the 5 points
   predicted. At the threshold fixed on month 5 it catches **58.0%** while flagging **5.92%** of honest
   applicants (6.49% in month 6, 5.29% in month 7). On every version the fixed threshold flagged 5.5-6.2% of
   honest applicants instead of 5%.
2. **Fairness.** Honest applicants aged 50 or more are wrongly flagged **14.06%** of the time, against **4.35%**
   for younger applicants (predictive equality **0.31**), in line with the paper. Different fraud rates between
   age groups go with this gap (Base, V2, V4), but are not the only route: on Variants III and V the groups have
   the same fraud rate, yet LightGBM's ratio is 0.19 while logistic regression's is about 0.5 (post-test).
3. **A silent failure.** On Variant V, where the pattern that made frauds easy to separate in months 0-5
   disappears afterwards, the model's TPR falls from **76.2%** in month 5 to **37.8%** in months 6-7. None of the
   three label-free signals is worse than on the base data, where nothing goes wrong: largest input PSI 4.18 vs
   4.26 (0.22 vs 0.25 without four trending counts), score PSI 0.007 vs 0.020, alert rate 6.3% vs 6.7%. This is
   largely arithmetic: with about 1% fraud, losing 38 points of TPR can move the alert rate by at most about 0.4
   points, less than the threshold's normal drift. Retraining at the start of month 7 with the labels then
   available does not help: at the same month-7 alert rate it changes Variant V's TPR by -0.2 points (post-test;
   the planned comparison, at the same month-6 alert share, showed +1.3, which came from extra alerts).
4. **After month 5, no signal tracks the damage.** Over the blocks of months 6-7, the Spearman correlation
   between the size of the TPR change and each signal is -0.04 (input PSI), -0.22 (alert rate) and **-0.30**
   (score PSI) (post-test). The planned P6 analysis, over 72 blocks including month 5, gave 0.39, 0.33 and
   0.29; those positive values come from the month-5 blocks, which belong to the reference month. Input drift is
   driven in every version by `velocity_4w`, a count of recent applications that falls month after month.
5. **The operating point matters as much as the model.** At its own month-5 threshold, logistic regression looked
   cheaper when a missed fraud costs 5 times a wrongly refused applicant (82.2 vs 87.9 per 1,000 applications),
   but only because its threshold drifted to a lower FPR (4.77% vs 5.92%). At the same FPR, LightGBM is cheaper at
   all three cost ratios on every version (Base at 5x: 79.7 vs 82.2; post-test).

Five of the seven predictions held; P2 (LightGBM at least 5 points better) and P6 (score drift tracks damage
better than input drift) failed. The data is synthetic and Variant V was built to change in this way: the
result shows that this blind spot exists and how large it can be, not how often it occurs with real fraud.

![Variant V loses half its frauds while no label-free signal looks worse than on Base](docs/images/silent_failure.png)

## 1. Terms

- **TPR** (true positive rate): share of frauds flagged. **FPR** (false positive rate): share of honest
  applications flagged. **Alert rate**: share of all applications flagged; available without labels.
- **Benchmark score**: TPR at 5% FPR with the threshold set on the test months themselves, as in the paper.
  Not usable in practice, since it needs future labels.
- **Operational score**: TPR and FPR on months 6-7 with the threshold set on month 5 at 5% FPR and kept fixed.
- **PSI** (population stability index): for one variable, the reference values are cut into 10 quantile bins
  and PSI = sum over bins of (q - p) ln(q / p), with p and q the reference and current shares (floored at
  1e-4). Categories are their own bins. Missing values are left out. Common reading: below 0.1 stable,
  0.1-0.25 moderate, above 0.25 major.
- **Input drift**: largest PSI over all inputs. **Score drift**: PSI of the model's scores.
- **Predictive equality**: lower FPR divided by higher FPR between applicants aged 50 or more and the others
  (1 = equal).
- **Intervals**: 95% stratified bootstrap (frauds and honest applications resampled separately), 2,000
  resamples. They cover the sampling of test applications only, not the model's random seed or the estimation
  of the threshold.

## 2. Design

| Period | Months | Use |
|---|---|---|
| Fit | 0-3 | training during development |
| Validation | 4 | every model and setting choice |
| Threshold month | 5 | threshold at 5% FPR; reference for monitoring (called "calibration" in the plan) |
| Test | 6-7 | opened once |

- Final models are refitted on months 0-4 (the labels a bank has at the start of month 6, with about one month
  of delay) and scored on months 5, 6 and 7. Every version gets its own models with the same settings.
- **Monitoring**: months 5, 6 and 7 are each split into 4 random blocks of equal size (the data has no time
  within a month, so the blocks are random splits, not weeks). For each block: input PSI against month 5, score
  PSI against month-5 scores, alert rate, and, with labels, TPR and FPR at the fixed threshold. Month 5's blocks
  are part of the reference month.
- **Retraining**: at the start of month 7, a model refitted on months 0-5 is compared with the static model on
  month 7. In the committed comparison its threshold flags the same share of month-6 applications as the static
  model; the post-test comparison also holds the month-7 alert rate equal.
- **Cost**: per 1,000 applications, a wrongly refused honest applicant costs 1 and a missed fraud 5, 20 or 50.
- Plan: [docs/plan.md](docs/plan.md) (commit `a027373`). Five deviations, all made before the test months were
  opened: [docs/deviations.md](docs/deviations.md). The test ran on commit `60fb9a7`, recorded in every result
  file. Audit: [docs/audit_2026-12.md](docs/audit_2026-12.md); post-test analyses:
  [docs/post_test.md](docs/post_test.md).

## 3. Data

- **BAF suite** (Jesus et al., arXiv 2211.13358), from Kaggle, CC BY-NC-SA 4.0. Rows were generated by a model
  trained on a real, private dataset of bank account openings. 31 inputs (5 categorical) and the label
  `fraud_bool`; Variants III and V add two inputs, `x1` and `x2`, that carry the separability bias.
- Base: 1,000,000 rows; per month 132,440 / 127,620 / 136,979 / 150,936 / 127,691 / 119,323 / 108,168 /
  96,843. Fraud rate months 0-5: 1.03% (by month 1.13, 0.94, 0.87, 0.92, 1.14, 1.18%); months 6-7: 1.40%
  (1.34%, 1.47%). Variants III-V have 241,672 test rows with 1.10% fraud (1.23%, 0.93%). Base, V1 and V2 share
  one generator run (same month sizes), V3-V5 another, so the versions are not independent replications.
- Missing values are coded -1 in six columns and as negative values in `intended_balcon_amount`; they are set
  to missing before modelling (`src/fraud/data.py`).
- `customer_age` is recorded by decade. The protected group is "50 or more" (deviation 1). Its share and fraud
  rate differ by version (months 0-5): Base 18.8% (2.21% fraud vs 0.75%), V1 11.1% (1.13% vs 1.01%), V2-V5
  50.6% (V2 1.70% vs 0.34%, V3 and V5 1.12% vs 1.09%, V4 1.83% vs 0.36%).
- `scripts/prepare.py` stores each version as a development file (months 0-5) and a test file (months 6-7);
  only `scripts/run_test.py` reads the test files. The test labels were not looked at before the test.

| Version | Change built in by the dataset authors |
|---|---|
| Base | none |
| Variant I | smaller older group, similar fraud rates |
| Variant II | different fraud rates between groups |
| Variant III | fraud easier to separate in one group (`x1`, `x2`) |
| Variant IV | as II in the training months only |
| Variant V | as III in months 0-5 only; the separating pattern disappears afterwards |

## 4. Models and model choice

- **LR**: logistic regression (C = 1) on standardised numeric inputs with median imputation and missing
  indicators, and one-hot categories.
- **LightGBM**: binary objective, learning rate 0.05, 80% row and column subsampling, L2 penalty 1, at least 100
  applications per leaf, seed 0.

Choice on month 4, fitted on months 0-3 ([docs/model_choice.md](docs/model_choice.md)):

| Base | Rounds | TPR at 5% FPR | AUC |
|---|---|---|---|
| LR | - | 53.2% | 0.899 |
| LGBM, 63 leaves | 140 | 55.4% | 0.909 |
| **LGBM, 31 leaves (chosen)** | 237 | **56.4%** | **0.912** |
| LGBM, 127 leaves, 200 per leaf | 101 | 56.5% | 0.908 |
| LGBM, 63 leaves, fraud weight 10 | 142 | 54.0% | 0.904 |
| LGBM, 63 leaves, learning rate 0.02 | 552 | 56.3% | 0.912 |

Month 4 has about 1,300 frauds, so one point of TPR is within noise; the 31-leaf setting ties for the best AUC and
is simpler than the slower alternative. Rounds by early stopping on month 4: Base 237, V1 386, V2 245, V3 435,
V4 229, V5 449 (typed into `run_test.py` from `docs/model_choice.md`).

## 5. Performance on the base data

| Base, months 6-7 (205,011 applications, 2,878 frauds) | TPR | FPR | Alert rate |
|---|---|---|---|
| LightGBM, operational | 58.0% | 5.92% | 6.65% |
| LightGBM, benchmark | 54.1% | 5.0% | |
| LR, operational | 50.0% | 4.77% | 5.41% |
| LR, benchmark | 50.9% | 5.0% | |

LightGBM flags 1,669 of the 2,878 frauds and 11,973 of the 202,133 honest applications. The benchmark gap
between LightGBM and LR is 3.3 points (2.1 to 4.7); on the other versions it is 5.0 (V1), 2.5 (V2), 11.4 (V3),
2.2 (V4) and 2.6 (V5) points. Refitting Base LightGBM with three other seeds gives benchmark TPR 54.2-55.0% and
operational FPR 6.05-6.06% (post-test): the seed moves these numbers by up to about one point, which the intervals
do not include; no verdict changes.

## 6. A threshold fixed in advance

| Base, LightGBM | Month 5 | Month 6 | Month 7 | Months 6-7 |
|---|---|---|---|---|
| FPR | 5.00% | 6.49% | 5.29% | 5.92% (5.82-6.02) |
| TPR | 54.0% | 58.1% | 57.9% | 58.0% |
| Alert rate | 5.58% | 7.18% | 6.07% | 6.65% |

In month 6 the review team receives about 30% more honest applications than budgeted. Over months 6-7 the FPR
was above 5% on every version (5.45% on V3 to 6.23% on V2). The interval holds the month-5 threshold fixed.

## 7. Fairness

![Honest applicants wrongly flagged, by age group](docs/images/fairness_age.png)

| Predictive equality, months 6-7 | Base | V1 | V2 | V3 | V4 | V5 |
|---|---|---|---|---|---|---|
| LightGBM | 0.31 | 0.82 | 0.14 | 0.19 | 0.15 | 0.19 |
| LR | 0.29 | 0.60 | 0.15 | 0.52 | 0.16 | 0.50 |

Where the older group has a higher fraud rate in the training months (Base, V2, V4), both models flag its honest
members much more often. Different fraud rates are not the only route, though (post-test): on V3 and V5 the
fraud rates are equal, yet LightGBM's ratio is 0.19, while LR's is about 0.5; there the extra inputs `x1`, `x2`,
built to separate fraud better in one group, carry the gap, and LightGBM uses them more. The mechanism was not
tested further, and no mitigation was tested. Public work on BAF reports that removing age only partly reduces
the gap and that group-specific thresholds close it at some cost in TPR (Section 14).

## 8. Cost depends on the operating point

| Base, cost per 1,000 applications | FPR | 5x | 20x | 50x |
|---|---|---|---|---|
| LightGBM, own month-5 threshold | 5.92% | 87.9 | 176.3 | 353.3 |
| LR, own month-5 threshold | 4.77% | 82.2 | 187.5 | 398.2 |
| LightGBM at LR's FPR (post-test) | 4.77% | **79.7** | **177.8** | **373.8** |

At each model's own fixed threshold, LR looked cheaper at 5x. That comes from the thresholds: on months 6-7
LR's drifted to a lower FPR than LightGBM's. At the same FPR, LightGBM is cheaper at all three ratios, on every
version. Neither model should run at a 5% FPR budget when missed fraud is cheap: thresholds chosen for cost on
month 5 give, at 5x, 63.0 (LightGBM) and 64.6 (LR) per 1,000 applications at FPRs of 1.2% and 0.8% (post-test).

## 9. Monitoring: a silent failure on Variant V

| Months 6-7 | Base | Variant V |
|---|---|---|
| TPR, month 5 → months 6-7 | 54.0% → 58.0% | 76.2% → 37.8% |
| Input PSI, largest over the 8 blocks | 4.26 | 4.18 |
| Same, without `velocity_6h`, `velocity_24h`, `velocity_4w`, `zip_count_4w` | 0.25 | 0.22 |
| Score PSI, largest over the 8 blocks | 0.020 | 0.007 |
| Alert rate, overall (largest block) | 6.65% (7.36%) | 6.30% (6.50%) |

Variant V's TPR is about 36-40% in every block of months 6 and 7. Its FPR stays at 5.9-6.1%: the model flags as
many applications as before, but fewer frauds among them. Its score distribution moves less than Base's. A bank
watching these three signals would see nothing worse than a healthy month, and would learn of the failure only
when month-6 labels arrive.

**Why it is silent.** In Variant V only the frauds' `x1`, `x2` values change (their mean is about 1.15-1.20 in
months 0-5 and about 0 afterwards; honest applications stay at 0). Since frauds are about 1% of applications,
the overall input and score distributions barely move, and the alert rate can move by at most prevalence × TPR
loss ≈ 1.1% × 38.4 points ≈ 0.42 points, less than the fixed threshold's normal drift (Base's alert rate rose by
1.6 points in month 6). Any label-free signal is close to blind to this kind of change at 1% prevalence; the
project measures how large the hidden loss can be. Strictly, this is a change in how frauds look,
P(x | fraud), which changes P(fraud | x); it is not pure concept drift, since the inputs move slightly.

Variant IV shows a smaller drop that was not predicted: TPR 54.4% in month 5 and 47.5% in months 6-7, with score
PSI at most 0.009. In V4 the older group's fraud rate is five times the younger group's in the training months
and equal in the test months, so the model's reliance on the group stops paying off.

## 10. Do the signals track the damage?

Spearman correlation between |TPR of the block − TPR of month 5| and each signal (post-test rows from
[docs/post_test.md](docs/post_test.md)):

| Blocks | Input PSI | Without counts | Score PSI | Alert rate vs 5% |
|---|---|---|---|---|
| All 72, incl. month 5 (committed P6) | 0.39 | 0.37 | 0.29 | 0.33 |
| Months 6-7 only (48) | -0.04 | -0.10 | -0.30 | -0.22 |

The committed P6 failed as written (score PSI did not beat input PSI). The positive values in that row come from
the 24 month-5 blocks: they are part of the reference month, so both their signals and their TPR change are near
zero by construction. Once the data has moved, no signal tracks the damage, and score drift runs the wrong way.
The blocks are not independent (4 random splits of each version-month, two generator runs), so no p-values are
given.

Input PSI mostly follows the calendar: its rank correlation with the month is 0.94. Averaged over blocks, the
largest input PSI is about 0.001 in month 5, 0.54-0.56 in month 6 and 4.1-4.2 in month 7 for every version, and
the input with the largest PSI is `velocity_4w` in all 48 blocks of months 6-7. That count stays within its
usual range (about 2,800-7,000) but its bulk moves down month after month (median 4,267 in month 5, 3,122 in month
7; 89.7% of month-7 values lie below month 5's 10th percentile). Without the four trending counts, input PSI
still reaches 0.21-0.25 in month 7 for every version. PSI also ignores missing values, whose share shifts
noticeably (Base `prev_address_months_count`: 82.6% missing in month 5, 65.3% in month 7), the same way in every
version.

## 11. Retraining with delayed labels

Month-7 TPR, static model (months 0-4) vs refitted at the start of month 7 (months 0-5):

| | Static (alert rate) | Refit, same month-6 share (committed) | Refit, same month-7 alert rate (post-test) | Difference at same month-7 alert rate |
|---|---|---|---|---|
| Base | 57.9% (6.07%) | 58.8% (6.22%) | 58.5% | +0.6 (-0.6 to +1.6) |
| V1 | 56.2% (6.67%) | 56.8% (6.50%) | 57.4% | +1.2 (-0.1 to +2.5) |
| V2 | 60.0% (7.00%) | 60.6% (7.05%) | 60.4% | +0.4 (-0.8 to +1.8) |
| V3 | 74.8% (5.42%) | 77.2% (6.13%) | 75.1% | +0.3 (-1.1 to +1.7) |
| V4 | 46.1% (6.08%) | 48.2% (6.76%) | 46.3% | +0.2 (-1.2 to +1.6) |
| V5 | 37.9% (6.36%) | 39.2% (7.30%) | 37.7% | -0.2 (-1.4 to +1.1) |

The committed comparison showed gains on V3 (+2.4), V4 (+2.0) and V5 (+1.3) with intervals above or at zero;
they came from the refitted model flagging 0.7-0.9 points more applications in month 7. At equal workload, one
more month of labels changes nothing measurable on any version; on Variant V, months 0-5 still contain the
pattern that disappeared. P7 (Base, less than 3 points) held and still holds.

## 12. Explanations

LightGBM's exact tree SHAP contributions (`pred_contrib`), Base, 20,000 test applications; mean absolute
contribution in log-odds: `device_os` 0.40, `phone_home_valid` 0.33, `housing_status` 0.33,
`prev_address_months_count` 0.30, `has_other_cards` 0.26, `keep_alive_session` 0.25,
`current_address_months_count` 0.25, `name_email_similarity` 0.23, `email_is_free` 0.21, `income` 0.20. They
describe what the model uses on generated data, not causes of fraud.

## 13. Predictions

Committed before the test (P5 reworded before the test, deviation 5). A prediction holds only if the whole
statement holds.

| | Prediction | Result | |
|---|---|---|---|
| P1 | Base LightGBM benchmark TPR between 45% and 65% | 54.1% | held |
| P2 | Base LightGBM at least 5 points above LR (benchmark) | 3.3 (2.1 to 4.7) | **failed** |
| P3 | Base operational FPR on months 6-7 between 3.5% and 6.5% | 5.92% (5.82 to 6.02) | held |
| P4 | Base predictive equality below 0.5 | 0.31 | held |
| P5 | V5's TPR change at least 3 points larger than Base's (absolute), with V5's largest input PSI within 25% of Base's | -38.4 vs +4.0; 4.18 vs 4.26 | held |
| P6 | Score PSI correlates better than input PSI with the absolute TPR change over all blocks | 0.29 vs 0.39 | **failed** |
| P7 | Base monthly refit changes month-7 TPR by less than 3 points | +0.8 (-0.4 to +2.0) | held |

P5's original wording ("largest input PSI of every block of months 6-7 below 0.1") was changed after a dry run of
the test script on development months (months 4-5 standing in for the test, no test file read) showed
`velocity_4w` with PSI between about 1 and 4.5 from one month to the next; the original would have failed for
that reason alone. Once reworded, its second clause was close to certain to hold, since `velocity_4w` dominates
every version's input PSI in the same way; P5 therefore adds little evidence, and the informative comparison is
the one without the trending counts (reported, not predicted). The dry run was not saved.

## 14. Related work, and what this project adds

- **The dataset**: Jesus et al. (NeurIPS 2022) introduce BAF and report TPR at 5% FPR and predictive equality by
  age for several models, with a fairness-blind LightGBM around 0.3.
- **BAF under drift and fairness, public projects** (not peer-reviewed): a LightGBM project with a threshold fixed
  on month 5 reports the same FPR overshoot (6.5% and 5.7% in months 6 and 7), a large `velocity_4w` PSI, an age
  FPR ratio of about 3 on Base and 5-6.6 on Variants II-V, and per-group thresholds as a fix
  ([UtkuFidan/explainable-fraud-detection](https://github.com/UtkuFidan/explainable-fraud-detection)); another
  studies threshold drift and recalibration strategies across the six versions
  ([dudailia/baf-threshold-drift](https://github.com/dudailia/baf-threshold-drift)); a third replays BAF day by
  day with delayed labels and reports velocity-feature PSI of 4-6.5 alarming every week, score PSI rarely
  alarming, and NannyML's CBPE missing a fall in AUC
  ([gowthyreddy/Fraud_detection_mlops](https://github.com/gowthyreddy/Fraud_detection_mlops)). A 2025 master's
  thesis on DiVA (diva2:1996472) monitors drift on the BAF variants; its full text could not be accessed for this
  report.
- **Peer-reviewed work on BAF variants under shift**: Bhuiyan et al., "The Explainability-Reliability Gap in Fraud
  Detection", FinTech 5(3):77, 2026 (cross-variant evaluation, SHAP stability).
- **Monitoring without labels**: NannyML's confidence-based performance estimation (CBPE) and PAPE (Białek et
  al., arXiv 2401.08348) estimate performance under covariate shift, starting from the observation that
  input-drift checks do not quantify the effect on performance. Feedzai's SAMM (Pinto et al., arXiv 1908.04240)
  addresses monitoring of fraud models in production. Delayed labels in fraud are studied by Dal Pozzolo et al.
  (IEEE TNNLS, 2018) and in arXiv 2409.10111.
- **Concept drift**: a change in P(y | x) with P(x) fixed cannot be detected from the inputs alone (survey: Gama
  et al., ACM Computing Surveys, 2014); fully unsupervised drift detectors are benchmarked by Lukats et al.
  (International Journal of Data Science and Analytics, 2024).

The threshold overshoot, the age gap and the dominance of velocity features in PSI on BAF are therefore already
reported publicly. What this project adds is narrower: predictions committed before the test, including two that
failed; the operational and benchmark scores side by side; the three standard label-free signals compared block
by block with the realised TPR on all six versions; the size of Variant V's hidden loss and the arithmetic of
why label-free signals cannot see it at 1% prevalence; and retraining and cost compared at equal operating points.

## 15. Limits

- Synthetic data; real fraudsters adapt to the model, which a generator does not.
- Variant V was designed to break in this way; how often real fraud does is not measured.
- Eight months; blocks are random splits within a month, not time order. Base/V1/V2 and V3-V5 come from two
  generator runs, so versions are not independent replications.
- One model family with fixed settings plus a linear baseline; one FPR budget (5%); one protected attribute
  in two groups.
- Cost ratios are assumptions.
- A one-month label delay is optimistic for fraud (chargebacks can take longer); the month-7 refit assumes
  month-5 labels are complete.
- Only the standard signals were tested, not performance estimators such as CBPE or PAPE (which target covariate
  shift; one public BAF project reports CBPE missing a fall in AUC).
- PSI as implemented ignores missing values and categories unseen in the reference month.
- No mitigation of the fairness gap was tested.
- Many comparisons without correction: intervals are descriptive, and they do not include the model seed.
- The cleaning step treats `credit_risk_score = -1` as missing although the column can be negative (470 of
  794,989 development rows, 0.06%); kept as tested.
- Several analyses in this report were added after the test; they are labelled post-test and do not change
  any committed verdict.
- Commit times are local and cannot be verified by an outsider before publication.

## 16. Reproduce

Python 3.10+, versions in `requirements.txt`. The dataset is not included: download it from
[Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). The test script needs
a git clone (it checks that the code is committed), not a ZIP download.

```bash
pip install -r requirements.txt
python scripts/prepare.py path/to/archive.zip   # unzips into data/raw/, writes development and test files
python scripts/explore.py                       # data check (months 0-5 labels only)
python scripts/validate.py lr                   # model choice on month 4 (appends to results/validation.jsonl)
python scripts/validate.py lgbm --config c2     # also c1, c3, c4, c5; --version V1 ... V5
python scripts/run_test.py Base                 # then V1 ... V5; refuses to run on uncommitted code
python scripts/run_test.py report               # results/test/summary.json
python scripts/post_test.py Base                # post-test re-analysis; repeat per version, then 'seeds', 'report'
python scripts/figures.py                       # docs/images/
pytest -q                                       # unit tests of the scores and cleaning rules
```

Everything runs on a laptop CPU; no GPU is needed.

## Data and licences

Code: MIT ([LICENSE](LICENSE)). The BAF dataset (Jesus et al., NeurIPS 2022, Feedzai) is under CC BY-NC-SA 4.0
and is not included; the result files and figures computed from it are shared under the same licence, with
credit, for non-commercial use ([DATA_LICENSE.md](DATA_LICENSE.md)).
