# A bank-account fraud model run as in production: performance, fairness, and what label-free monitoring sees

## Summary

Feedzai's Bank Account Fraud suite (BAF; Jesus et al., NeurIPS 2022) contains six synthetic versions of one
million bank account applications over eight months: a base version and five variants, each with a known kind of
bias or change. Most work on it trains on months 0-5 and reports the true positive rate (TPR) at 5% false
positive rate (FPR) on months 6-7, with the threshold set on the test months themselves. This project runs the
same models the way a bank would: train on months 0-4, fix the threshold on month 5 (the last labelled month),
apply it unchanged to months 6-7, and watch the three signals a bank can compute before fraud labels arrive
(input drift, score drift, alert rate). Plan, predictions, model choice and every deviation were committed to git
before the test months were opened, and the test script refuses to run otherwise.

1. **Performance (Base).** LightGBM catches **54.1%** of frauds at 5% FPR (benchmark score), against **50.9%**
   for logistic regression: a gap of **3.3 points** (95% interval 2.1 to 4.7), smaller than the 5 points
   predicted. At the threshold fixed on month 5 it catches **58.0%** while flagging **5.92%** of honest
   applicants (6.49% in month 6, 5.29% in month 7). On every version the fixed threshold flagged 5.5-6.2% of
   honest applicants instead of 5%.
2. **Fairness.** Honest applicants aged 50 or more are wrongly flagged **14.06%** of the time, against **4.35%**
   for younger applicants (predictive equality **0.31**), in line with the paper. Logistic regression is no
   fairer (0.29). In the training months the older group's fraud rate is about three times higher (2.21% vs
   0.75%).
3. **A silent failure.** On Variant V, where a pattern that made fraud easy to separate in months 0-5 is removed
   afterwards, the model's TPR falls from **76.2%** in month 5 to **37.8%** in months 6-7. The three label-free
   signals are no worse than on the base data, where nothing goes wrong: largest input PSI 4.18 vs 4.26 (0.22
   vs 0.25 without four trending counts), score PSI 0.007 vs 0.020, alert rate 6.3% vs 6.7%. Retraining at the
   start of month 7 with the labels then available adds 1.3 points (0.0 to 2.5).
4. **None of the signals tracks the damage.** Across 72 blocks (6 versions, 4 random blocks of each of months
   5-7), the Spearman correlation between the size of the TPR change and each signal is 0.39 (input PSI), 0.33
   (alert rate) and 0.29 (score PSI). Input drift is driven in every version by `velocity_4w`, a count of recent
   applications that falls every month: it would raise a "major change" alarm in month 7 for all six versions.
5. **Cost decides the model.** With a missed fraud costing 5 times a wrongly refused applicant, logistic
   regression's operating point is cheaper (82.2 vs 87.9 per 1,000 applications); at 20 and 50 times, LightGBM's
   is (176.3 vs 187.5; 353.3 vs 398.2).

Five of the seven predictions held; P2 (LightGBM at least 5 points better) and P6 (score drift tracks damage
better than input drift) failed. The data is synthetic and Variant V was built to change in this way: the
result shows that this blind spot exists and how large it can be, not how often it occurs with real fraud.

![Variant V loses half its frauds while every label-free signal looks like Base](docs/images/silent_failure.png)

## 1. Terms

- **TPR** (true positive rate): share of frauds flagged. **FPR** (false positive rate): share of honest
  applications flagged. **Alert rate**: share of all applications flagged; available without labels.
- **Benchmark score**: TPR at 5% FPR with the threshold set on the test months themselves, as in the paper.
  Not usable in practice, since it needs future labels.
- **Operational score**: TPR and FPR on months 6-7 with the threshold set on month 5 at 5% FPR and kept fixed.
- **PSI** (population stability index): for one variable, the reference values are cut into 10 quantile bins
  and PSI = sum over bins of (q - p) ln(q / p), with p and q the reference and current shares (floored at
  1e-4). Categories are their own bins. Common reading: below 0.1 stable, 0.1-0.25 moderate, above 0.25 major.
- **Input drift**: largest PSI over all inputs. **Score drift**: PSI of the model's scores.
- **Predictive equality**: lower FPR divided by higher FPR between applicants aged 50 or more and the others
  (1 = equal).
- **Intervals**: 95% stratified bootstrap (frauds and honest applications resampled separately), 2,000
  resamples.

## 2. Design

| Period | Months | Use |
|---|---|---|
| Fit | 0-3 | training during development |
| Validation | 4 | every model and setting choice |
| Calibration | 5 | threshold at 5% FPR; reference for monitoring |
| Test | 6-7 | opened once |

- Final models are refitted on months 0-4 (the labels a bank has at the start of month 6, with about one month
  of delay) and scored on months 5, 6 and 7. Every version gets its own models with the same settings.
- **Monitoring**: months 5, 6 and 7 are each split into 4 random blocks of equal size (the data has no time
  within a month). For each block: input PSI against month 5, score PSI against month-5 scores, alert rate, and,
  with labels, TPR and FPR at the fixed threshold. Month 5's blocks are "no change" points.
- **Retraining**: at the start of month 7, a model refitted on months 0-5 is compared with the static model on
  month 7. Its threshold flags the same share of month-6 applications as the static model (same review
  workload), since no unseen labelled month is left to set a 5% FPR threshold on.
- **Cost**: per 1,000 applications, a wrongly refused honest applicant costs 1 and a missed fraud 5, 20 or 50.
- Plan: [docs/plan.md](docs/plan.md) (commit `a027373`). Five deviations, all made before the test months were
  opened: [docs/deviations.md](docs/deviations.md). The test ran on commit `60fb9a7`, recorded in every result
  file.

## 3. Data

- **BAF suite** (Jesus et al., arXiv 2211.13358), from Kaggle, CC BY-NC-SA 4.0. Rows were generated by a model
  trained on a real, private dataset of bank account openings. 31 inputs (5 categorical) and the label
  `fraud_bool`; Variants III and V add two inputs, `x1` and `x2`, that carry the separability bias.
- Base: 1,000,000 rows; per month 132,440 / 127,620 / 136,979 / 150,936 / 127,691 / 119,323 / 108,168 /
  96,843. Fraud rate months 0-5: 1.03% (by month 1.13, 0.94, 0.87, 0.92, 1.14, 1.18%); months 6-7: 1.40%
  (1.34%, 1.47%). Variants III-V have 241,672 test rows with 1.10% fraud (1.23%, 0.93%).
- Missing values are coded -1 in six columns and as negative values in `intended_balcon_amount`; they are set
  to missing before modelling (`src/fraud/data.py`).
- `customer_age` is recorded by decade. The protected group is "50 or more" (18.8% of applicants in months 0-5;
  deviation 1), whose fraud rate in months 0-5 is 2.21% against 0.75% for younger applicants.
- `scripts/prepare.py` stores each version as a development file (months 0-5) and a test file (months 6-7);
  only `scripts/run_test.py` reads the test files. The test labels were not looked at before the test.

| Version | Change built in by the dataset authors |
|---|---|
| Base | none |
| Variant I | smaller older group (10%), same fraud rate in both groups |
| Variant II | different fraud rates between groups |
| Variant III | fraud easier to separate in one group |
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
V4 229, V5 449.

## 5. Performance on the base data

| Base, months 6-7 (205,011 applications, 2,878 frauds) | TPR | FPR | Alert rate |
|---|---|---|---|
| LightGBM, operational | 58.0% | 5.92% | 6.65% |
| LightGBM, benchmark | 54.1% | 5.0% | |
| LR, operational | 50.0% | 4.77% | 5.41% |
| LR, benchmark | 50.9% | 5.0% | |

LightGBM flags 1,669 of the 2,878 frauds and 11,973 of the 202,133 honest applications. The benchmark gap
between LightGBM and LR is 3.3 points (2.1 to 4.7); on the other versions it is 5.0 (V1), 2.5 (V2), 11.4 (V3),
2.2 (V4) and 2.6 (V5) points.

## 6. A threshold fixed in advance

| Base, LightGBM | Month 5 | Month 6 | Month 7 | Months 6-7 |
|---|---|---|---|---|
| FPR | 5.00% | 6.49% | 5.29% | 5.92% (5.82-6.02) |
| TPR | 54.0% | 58.1% | 57.9% | 58.0% |
| Alert rate | 5.58% | 7.18% | 6.07% | 6.65% |

In month 6 the review team receives about 30% more honest applications than budgeted. Over months 6-7 the FPR
was above 5% on every version (5.45% on V3 to 6.23% on V2).

## 7. Fairness

![Honest applicants wrongly flagged, by age group](docs/images/fairness_age.png)

At the operational threshold, LightGBM's predictive equality is 0.31 on Base (14.06% vs 4.35%), 0.82 on V1,
0.14 on V2, 0.19 on V3, 0.15 on V4 and 0.19 on V5; LR gives 0.29 on Base. The variant with equal fraud rates
between groups (V1) is the only one close to parity, consistent with the gap coming from the difference in
fraud rates between groups in the training data. No mitigation was tested.

## 8. Cost

| Base, cost per 1,000 applications | Missed fraud = 5 | 20 | 50 |
|---|---|---|---|
| LightGBM | 87.9 | **176.3** | **353.3** |
| LR | **82.2** | 187.5 | 398.2 |

Each model at its own operational threshold. LR flags fewer honest applicants (4.77% vs 5.92%) and catches fewer
frauds, so it is the cheaper operating point only when missed fraud is cheap. On V3, where LightGBM's lead is
largest, LightGBM is cheaper at all three ratios.

## 9. Monitoring: a silent failure on Variant V

| Months 6-7 (drift: largest value over the 8 blocks) | Base | Variant V |
|---|---|---|
| TPR, month 5 → months 6-7 | 54.0% → 58.0% | 76.2% → 37.8% |
| Input PSI | 4.26 | 4.18 |
| Input PSI without `velocity_6h`, `velocity_24h`, `velocity_4w`, `zip_count_4w` | 0.25 | 0.22 |
| Score PSI | 0.020 | 0.007 |
| Alert rate | 6.7% | 6.3% |

Variant V's TPR is about 36-40% in every block of months 6 and 7, from the first block of month 6. Its FPR stays
at 5.9-6.1%: the model flags as many applications as before, but the wrong ones. Its score distribution moves
less than Base's. A bank watching these three signals would see nothing different from a healthy month, and would
learn of the failure only when month-6 labels arrive.

Variant IV shows a smaller drop that was not predicted: TPR 54.4% in month 5 and 47.5% in months 6-7, with score
PSI at most 0.009. In V4 the fraud-rate gap between age groups exists in the training months only.

This is concept drift: the relationship between inputs and fraud changes while the inputs do not. Signals that
look only at inputs and scores cannot detect it in principle; the measurement here gives its size on a public
benchmark under a production-style setup.

## 10. Do the signals track the damage?

Spearman correlation, over the 72 blocks, between |TPR of the block − TPR of month 5| and each signal: input PSI
**0.39**, alert rate (|alert rate − 5%|) **0.33**, score PSI **0.29**.

The input PSI mostly measures the calendar. Averaged over blocks, the largest input PSI is about 0.001 in month
5, 0.54-0.56 in month 6 and 4.1-4.2 in month 7 for **every** version, and the input with the largest PSI is
`velocity_4w` in all 48 blocks of months 6-7. That count falls every month in the data (average 6,189 in month 0,
4,285 in month 5). Without the four trending counts, input PSI still reaches 0.21-0.25 in month 7 for every
version. Since all versions also show some TPR change in months 6-7, the correlation with input PSI comes largely
from both growing with time.

## 11. Retraining with delayed labels

Month-7 TPR, static model (months 0-4) vs refitted at the start of month 7 (months 0-5), same alert share on
month 6:

| | Static | Refit | Difference (95% interval) |
|---|---|---|---|
| Base | 57.9% | 58.8% | +0.8 (-0.4 to +2.0) |
| V1 | 56.2% | 56.8% | +0.6 (-0.7 to +1.8) |
| V2 | 60.0% | 60.6% | +0.6 (-0.7 to +1.9) |
| V3 | 74.8% | 77.2% | +2.4 (+1.0 to +3.9) |
| V4 | 46.1% | 48.2% | +2.0 (+0.5 to +3.6) |
| V5 | 37.9% | 39.2% | +1.3 (0.0 to +2.5) |

One more month of labels does not repair Variant V: months 0-5 still contain the pattern that disappeared.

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
that reason alone.

## 14. Related work, and what this project adds

- **The dataset**: Jesus et al. (NeurIPS 2022) introduce BAF and report TPR at 5% FPR and predictive equality by
  age for several models, with a fairness-blind LightGBM around 0.3. Later work on BAF mostly proposes models or
  fairness methods under the standard split and the benchmark score.
- **Monitoring without labels**: performance-estimation methods such as CBPE and PAPE (Białek et al., arXiv
  2401.08348) start from the observation that input-drift checks do not quantify the effect of a shift on
  performance, and estimate performance under covariate shift. Feedzai's SAMM (arXiv 1908.04240) addresses
  monitoring of fraud models in production. Delayed labels in fraud streams are studied, for example, in arXiv
  2409.10111 and by Dal Pozzolo et al. (IEEE TNNLS, 2018).
- **Concept drift**: a change of the conditional distribution of the label given the inputs cannot be detected
  from the inputs alone (survey: Gama et al., ACM Computing Surveys, 2014).

What this project adds is a measurement, not a method: a production-style evaluation of BAF (threshold fixed in
advance, reported next to the benchmark score), the standard label-free signals measured block by block on all
six versions against the realised TPR, and predictions committed before the test, including two that failed.

## 15. Limits

- Synthetic data; real fraudsters adapt to the model, which a generator does not.
- Variant V was designed to break in this way; how often real fraud does is not measured.
- Eight months; "weeks" are random blocks within a month, not time order.
- One model family with fixed settings plus a linear baseline; one FPR budget (5%); one protected attribute
  in two groups.
- Cost ratios are assumptions.
- Only the standard signals were tested, not performance estimators such as CBPE or PAPE (which target covariate
  shift and would not be expected to see pure concept drift either).
- No mitigation of the fairness gap was tested.
- Many comparisons without correction: intervals are descriptive.
- The cleaning step treats `credit_risk_score = -1` as missing although the column can be negative (470 of
  794,989 development rows, 0.06%); kept as tested.
- Commit times are local and cannot be verified by an outsider before publication.

## 16. Reproduce

Python 3.10+, versions in `requirements.txt`. The dataset is not included: download it from
[Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).

```bash
pip install -r requirements.txt
python scripts/explore.py                       # data check (months 0-5 labels only)
python scripts/prepare.py path/to/archive.zip   # development and test files per version
python scripts/validate.py lr                   # model choice on month 4 (results/validation.jsonl)
python scripts/validate.py lgbm --config c2     # also c1, c3, c4, c5; --version V1 ... V5
python scripts/run_test.py Base                 # then V1 ... V5; refuses to run on uncommitted code
python scripts/run_test.py report               # results/test/summary.json
python scripts/figures.py                       # docs/images/
pytest -q
```

Everything runs on a laptop CPU; no GPU is needed.

## Data and licences

Code: MIT ([LICENSE](LICENSE)). The BAF dataset (Jesus et al., NeurIPS 2022, Feedzai) is under CC BY-NC-SA 4.0
and is not included; the result files and figures computed from it are shared under the same licence, with
credit, for non-commercial use ([DATA_LICENSE.md](DATA_LICENSE.md)).
