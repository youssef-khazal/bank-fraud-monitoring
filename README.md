# bank-fraud-monitoring

**A bank-account fraud model, run the way a bank would run it: how much fraud does it catch, who does it
wrongly flag, and would the usual monitoring notice if it stopped working?**

When someone opens a bank account online, a model scores the application and the riskiest ones go to a
human reviewer. Two things make this hard: fraud is rare (about 1 application in 100), and the bank learns
which accounts were fraudulent only weeks later. Until then, the only warning signs are the ones that need
no labels: do the applications look different, do the scores look different, is the model flagging more
people? This project trains a LightGBM model on Feedzai's Bank Account Fraud suite (NeurIPS 2022), fixes
its threshold in advance as in production, and measures what those warning signs show when the model
breaks.

![Four panels, months 5 to 7, Base data vs Variant V: Variant V's share of frauds caught falls from about 76% to 38% in months 6-7, while input drift, score drift and the share of applications flagged are no worse than on the Base data](docs/images/silent_failure.png)

<sub>Variant V is a version of the data in which the frauds' telltale pattern disappears after month 5. The
model loses half its frauds; the three signals available without labels are no worse than on the Base
data, where nothing goes wrong. Dots are random quarters of each month, not weeks.</sub>

Data: 1 million synthetic but realistic applications over 8 months, in six versions (Base and five
variants, each with a known kind of bias or change). Months 0-4 train the models, month 5 sets the
threshold (5% of honest applicants flagged), months 6-7 are the test, opened once. The plan, the seven
predictions and every change to them were committed before the test ran. Analyses run after the test,
on the same models, are marked *post-test* ([docs/post_test.md](docs/post_test.md)); no committed verdict was
changed. The project was audited before publication ([docs/audit_2026-12.md](docs/audit_2026-12.md)).

## Results (months 6-7, about 205,000 to 242,000 applications per version)

| | Frauds caught | Honest applicants flagged |
|---|---|---|
| LightGBM, threshold fixed on month 5 (as in production) | 58.0% | 5.9% |
| LightGBM, threshold set on the test months (benchmark) | 54.1% | 5.0% |
| Logistic regression, benchmark | 50.9% | 5.0% |

- **A silent failure.** On Variant V the model catches 76% of frauds in month 5 and 38% in months 6-7.
  Input drift (largest PSI 4.18 vs 4.26 on Base), score drift (0.007 vs 0.020) and the share flagged
  (6.3% vs 6.7%) are no worse than on the Base data. Mostly arithmetic: with 1% fraud, losing 38 points
  of detection moves the share flagged by at most about 0.4 points, less than the threshold's normal
  drift. Only the labels show it, a month late, and retraining with them does not help (−0.2 points at
  the same workload, post-test).
- **After month 5, no label-free signal tracks the damage.** Over the blocks of months 6-7, their rank
  correlation with the loss in frauds caught is −0.04 (input drift), −0.22 (share flagged) and −0.30
  (score drift) (post-test). The planned analysis, which included month 5's own blocks, gave 0.29-0.39.
- **Older applicants are flagged three times as often.** Honest applicants aged 50 or more are wrongly
  flagged 14.06% of the time, against 4.35% for the others (ratio 0.31). On Variants III and V the two
  groups have the same fraud rate, yet LightGBM's ratio is 0.19 (logistic regression about 0.5).
- **A threshold set in advance drifts.** Set to flag 5% of honest applicants on month 5, it flags 6.5% in
  month 6 and 5.3% in month 7 (5.5% to 6.2% over both months, depending on the version).
- **LightGBM is only slightly better than logistic regression**: 3.3 points on Base (95% interval 2.1 to
  4.7), short of the 5 points predicted. At the same false-positive rate LightGBM is also cheaper at every
  cost ratio tested (post-test); logistic regression only looked cheaper at its own fixed threshold, which
  drifted to flag fewer honest applicants.

![Share of frauds caught at the threshold fixed on month 5, month 5 vs months 6-7, for the six versions of the data](docs/images/month5_vs_test.png)

| Prediction (written before the test) | Result |
|---|---|
| P1. LightGBM catches 45-65% of frauds (benchmark) | Held: 54.1% |
| P2. LightGBM beats logistic regression by at least 5 points | **Failed**: 3.3 points |
| P3. The fixed threshold flags 3.5-6.5% of honest applicants | Held: 5.9% |
| P4. Predictive equality by age below 0.5 | Held: 0.31 |
| P5. Variant V's change is at least 3 points larger than Base's, while its input drift stays within 25% of Base's (reworded before the test, see deviations) | Held: -38.4 vs +4.0 points |
| P6. Score drift tracks the damage better than input drift | **Failed**: 0.29 vs 0.39 (both from month 5's blocks; after month 5, neither) |
| P7. Retraining every month changes month-7 results by less than 3 points | Held: +0.8 points (+0.6 at the same workload) |

![Honest applicants wrongly flagged, months 6-7, Base data: 14.06% for applicants aged 50 and over, 4.35% for the others](docs/images/fairness_age.png)

**Limits.** The data is synthetic, and Variant V was built by its authors to change in this way: the
result shows that this blind spot exists and how large it can be, not how often real fraud behaves so.
The threshold drift, the age gap and drifting velocity features on BAF are also reported by public
projects (REPORT, section 14). Monitoring without labels is an active research topic (for example CBPE or
PAPE); this project measures the standard signals and proposes no new method. The model explanations
(SHAP) rank device operating system, home phone validity, housing status, months at previous address and
having other cards first; they describe the model, not the causes of fraud.

Full write-up, with related work and every number: **[REPORT.md](REPORT.md)**. Test tables:
[docs/results_test.md](docs/results_test.md). Plan and predictions: [docs/plan.md](docs/plan.md); changes
made before the test and why: [docs/deviations.md](docs/deviations.md); model choice on the validation
month: [docs/model_choice.md](docs/model_choice.md); the audit: [docs/audit_2026-12.md](docs/audit_2026-12.md);
analyses added after the test: [docs/post_test.md](docs/post_test.md).

## Repository

| Path | Content |
|---|---|
| `src/fraud/` | Data loading and cleaning, models, scores (TPR at fixed FPR, fairness, cost, PSI) |
| `scripts/prepare.py` | Splits each version into development (months 0-5) and test (months 6-7) files |
| `scripts/explore.py`, `scripts/validate.py` | Data check and model choice, on months 0-5 only |
| `scripts/run_test.py` | The test: refuses to run unless the plan is committed; writes `results/test/` |
| `scripts/post_test.py` | Re-analysis added after the test (same models; writes `results/post_test.json`) |
| `scripts/figures.py` | The figures above, from the saved results |
| `tests/` | Unit tests of the scores and cleaning rules (run on every push) |

## Run it

Requires Python 3.10+. Download the dataset from
[Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) (about 560 MB).

```bash
pip install -r requirements.txt
python scripts/prepare.py path/to/archive.zip     # data/prepared/<version>_dev and _test files
python scripts/validate.py lgbm --config c2       # model choice: fit months 0-3, score month 4
python scripts/run_test.py Base                   # then V1 ... V5 (needs a git clone, not a ZIP)
python scripts/run_test.py report                 # checks the predictions
python scripts/post_test.py Base                  # post-test re-analysis: each version, then seeds, report
python scripts/figures.py
pytest -q
```

## Data and licences

Code: MIT ([LICENSE](LICENSE)). The BAF dataset (Jesus et al., NeurIPS 2022, Feedzai) is under CC BY-NC-SA
4.0 and is not included; the results and figures computed from it are shared under the same licence, with
credit, for non-commercial use ([DATA_LICENSE.md](DATA_LICENSE.md)).
