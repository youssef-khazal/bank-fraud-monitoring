# Plan: a bank fraud model, and whether its monitoring would have warned us

Written 13 Dec 2026, before any model was trained and before the labels of months 6 and 7 were looked at.
Committed to git before the test months are used; the commit date is the proof. Later changes go to
`docs/deviations.md` with their date and reason.

## 1. Questions
1. How well does a standard gradient-boosting model catch fraudulent bank account applications when the
   bank tolerates a fixed share of honest applicants being flagged, and how does a threshold fixed in
   advance behave once the data moves on?
2. Is the model fair to older applicants (wrongly flagged as often as younger ones)?
3. **Monitoring:** when the data changes, do the usual monitoring signals, available before the fraud labels
   arrive, warn us? Which signal tracks the real change in performance, and does retraining help?

## 2. Data, and what was looked at before this plan
Feedzai's Bank Account Fraud suite (NeurIPS 2022, CC BY-NC-SA 4.0): six synthetic versions (Base and
Variants I-V) of one million bank account applications each, months 0-7, label `fraud_bool`.
Seen before this plan (`scripts/explore.py`): Base has 1,000,000 rows, 31 inputs (5 categorical); rows per
month 132,440 / 127,620 / 136,979 / 150,936 / 127,691 / 119,323 / 108,168 / 96,843; fraud rate 1.03% over
months 0-5. Missing values are coded -1 (or negative for `intended_balcon_amount`). **The labels of months
6 and 7 have not been looked at, in any version.** From the paper: fraud prevalence rises over the months;
Variant IV changes the fraud-rate gap between age groups at the test period; Variant V removes, after month
5, a bias that made fraud easier to separate in months 0-5.

## 3. Periods (all versions)
| Period | Months | Used for |
|---|---|---|
| Fit | 0-3 | fitting during development |
| Validation | 4 | every model and setting choice |
| Calibration | 5 | final threshold (the most recent labelled month, as a bank would have) |
| Test | 6-7 | run once, by a script that refuses to run unless plan and code are committed |

Final models are refitted on months 0-4 (the labels a bank would have when month 6 starts, with a delay of
about one month). The protected groups are applicants aged 50 or more and applicants under 50 (as in
the paper; age is recorded by decade).

## 4. Models
- **LR:** logistic regression on standardised numeric inputs and one-hot categories (baseline).
- **LGBM:** LightGBM; settings chosen on the validation month only.
Each version of the data gets its own models, same settings.

## 5. Scores
- **Operational score:** the threshold is set on month 5 so that 5% of honest applicants are flagged, then
  applied unchanged to months 6-7. Reported: share of frauds caught (TPR), share of honest applicants
  flagged (FPR), alert rate.
- **Benchmark score (as in the paper):** TPR when the threshold is set on the test months themselves at 5%
  FPR. Reported for comparison only, since a bank cannot set it that way.
- **Fairness:** predictive equality = lower FPR divided by higher FPR between the two age groups, at the
  operational threshold (1 = equal).
- **Cost view:** expected cost per 1,000 applications with a missed fraud costing 20 times a wrongly
  refused honest applicant; the ratio is an assumption, so results are also given for 5x and 50x.
- **Explanations:** SHAP values of LGBM (global importance; examples for flagged applications).
- Uncertainty: bootstrap over applications (2,000 resamples) for TPR and FPR differences.

## 6. Monitoring study
"Live" months are 5, 6 and 7, each split into 4 random blocks of equal size ("weeks"; the data has no time
within a month, so blocks are exchangeable). The deployed model is the final LGBM; the reference period is
month 4. For each block and each version, measured without labels:
- **input drift:** largest population stability index (PSI) over the 31 inputs;
- **score drift:** PSI of the model's score distribution;
- **alert rate:** share of applications above the threshold.
And with labels (what actually happened): TPR and FPR at the threshold. Labels are assumed to arrive one
month late. Retraining rules compared on months 6-7: **static** (fitted once on 0-4), **monthly** (refitted
at the start of month 7 on months 0-5).

## 7. Predictions (committed before the test months are used)
- **P1.** On Base, LGBM catches between 45% and 65% of frauds at the benchmark score (5% FPR).
- **P2.** On Base, LGBM catches at least 5 points more frauds than LR at the benchmark score.
- **P3.** On Base, the operational threshold fixed on month 5 gives an FPR between 3.5% and 6.5% on
  months 6-7.
- **P4.** On Base, predictive equality between age groups is below 0.5 (applicants aged 50 or more are
  flagged wrongly more often), at the operational threshold.
- **P5.** On Variant V, LGBM's TPR at the operational threshold changes between month 5 and months 6-7 by
  at least 3 points more (in absolute value) than on Base, while Variant V's largest input PSI over the
  blocks of months 6-7 is within 25% of Base's (input monitoring shows the same picture for both).
- **P6.** Across all versions and blocks of months 5-7, the absolute change in TPR (vs month 5) correlates
  better with score drift than with input drift (Spearman, both reported).
- **P7.** On Base, monthly refitting changes month-7 TPR at the operational threshold by less than 3
  points compared with the static model.
A prediction holds only if the whole statement holds. All are reported, held or failed.

## 8. Limits known in advance
- Synthetic data from a generator: its drift may be simpler than real fraud, where fraudsters adapt.
- Only eight months; "weeks" are random blocks, not real time order.
- The cost ratio is an assumption; the 5% FPR budget follows the paper.
