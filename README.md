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

![Four panels, month 5 to month 7, Base data vs Variant V: Variant V's share of frauds caught falls from about 76% to 38% at the start of month 6, while input drift, score drift and the share of applications flagged look the same as on the Base data](docs/images/silent_failure.png)

<sub>Variant V is a version of the data in which the link between the applications and fraud changes after
month 5. The model loses half its frauds; the three signals available without labels stay where they are
on the Base data, where nothing goes wrong.</sub>

Data: 1 million synthetic but realistic applications over 8 months, in six versions (Base and five
variants, each with a known kind of bias or change). Months 0-4 train the models, month 5 sets the
threshold (5% of honest applicants flagged), months 6-7 are the test, opened once. The plan, the seven
predictions and every change to them were committed before the test ran.

## Results (months 6-7, about 205,000 to 242,000 applications per version)

| | Frauds caught | Honest applicants flagged |
|---|---|---|
| LightGBM, threshold fixed on month 5 (as in production) | 58.0% | 5.9% |
| LightGBM, threshold set on the test months (benchmark) | 54.1% | 5.0% |
| Logistic regression, benchmark | 50.9% | 5.0% |

- **A silent failure.** On Variant V the model catches 76% of frauds in month 5 and 38% in months 6-7.
  Input drift (largest PSI 4.18 vs 4.26 on Base), score drift (0.007 vs 0.020) and the share flagged
  (6.3% vs 6.7%) are no worse than on the Base data. Only the labels show it, a month late; retraining
  then with months 0-5 adds 1.3 points, because those months still carry the pattern that disappeared.
- **None of the label-free signals tracks the damage.** Across 72 blocks of data (6 versions, 12 blocks),
  their rank correlation with the change in frauds caught is 0.29 (score drift), 0.39 (input drift) and
  0.33 (share flagged).
- **Older applicants are flagged three times as often.** Honest applicants aged 50 or more are wrongly
  flagged 14.06% of the time, against 4.35% for the others (ratio 0.31).
- **A threshold set in advance drifts.** Set to flag 5% of honest applicants on month 5, it flags 6.5% in
  month 6 and 5.3% in month 7 (5.5% to 6.2% over both months, depending on the version).
- **LightGBM is only slightly better than logistic regression**: 3.3 points on Base (95% interval 2.1 to
  4.7), short of the 5 points predicted. When a missed fraud costs 5 times a wrongly refused applicant,
  logistic regression's operating point is the cheaper one; at 20 and 50 times, LightGBM's.

![Share of frauds caught at the threshold fixed on month 5, month 5 vs months 6-7, for the six versions of the data](docs/images/month5_vs_test.png)

| Prediction (written before the test) | Result |
|---|---|
| P1. LightGBM catches 45-65% of frauds (benchmark) | Held: 54.1% |
| P2. LightGBM beats logistic regression by at least 5 points | **Failed**: 3.3 points |
| P3. The fixed threshold flags 3.5-6.5% of honest applicants | Held: 5.9% |
| P4. Predictive equality by age below 0.5 | Held: 0.31 |
| P5. Variant V's change is at least 3 points larger than Base's, while its input drift stays within 25% of Base's (reworded before the test, see deviations) | Held: -38.4 vs +4.0 points |
| P6. Score drift tracks the damage better than input drift | **Failed**: 0.29 vs 0.39 |
| P7. Retraining every month changes month-7 results by less than 3 points | Held: +0.8 points |

![Honest applicants wrongly flagged, months 6-7, Base data: 14.06% for applicants aged 50 and over, 4.35% for the others](docs/images/fairness_age.png)

**Limits.** The data is synthetic, and Variant V was built by its authors to change in this way: the
result shows that this blind spot exists and how large it can be, not how often real fraud behaves so.
Monitoring without labels is an active research topic (for example performance estimation methods such as
CBPE or PAPE); this project measures the standard signals and proposes no new method. The model explanations
(SHAP) rank device operating system, home phone validity, housing status, months at previous address and
having other cards first; they describe the model, not the causes of fraud.

Full write-up, with related work and every number: **[REPORT.md](REPORT.md)**. Raw tables: [docs/results_test.md](docs/results_test.md). Plan and predictions: [docs/plan.md](docs/plan.md);
changes made before the test and why: [docs/deviations.md](docs/deviations.md); model choice on the
validation month: [docs/model_choice.md](docs/model_choice.md).

## Repository

| Path | Content |
|---|---|
| `src/fraud/` | Data loading and cleaning, models, scores (TPR at fixed FPR, fairness, cost, PSI) |
| `scripts/prepare.py` | Splits each version into development (months 0-5) and test (months 6-7) files |
| `scripts/explore.py`, `scripts/validate.py` | Data check and model choice, on months 0-5 only |
| `scripts/run_test.py` | The test: refuses to run unless the plan is committed; writes `results/test/` |
| `scripts/figures.py` | The figures above, from the saved results |
| `tests/` | Checks of the scores and cleaning rules (run on every push) |

## Run it

Requires Python 3.10+. Download the dataset from
[Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) (about 560 MB).

```bash
pip install -r requirements.txt
python scripts/prepare.py path/to/archive.zip     # data/prepared/<version>_dev and _test files
python scripts/validate.py lgbm --config c2       # model choice: fit months 0-3, score month 4
python scripts/run_test.py Base                   # then V1 ... V5
python scripts/run_test.py report                 # checks the predictions
python scripts/figures.py
pytest -q
```

## Data and licences

Code: MIT ([LICENSE](LICENSE)). The BAF dataset (Jesus et al., NeurIPS 2022, Feedzai) is under CC BY-NC-SA
4.0 and is not included; the results and figures computed from it are shared under the same licence, with
credit, for non-commercial use ([DATA_LICENSE.md](DATA_LICENSE.md)).
