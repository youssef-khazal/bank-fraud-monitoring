# Deviations from the plan

Every change to `docs/plan.md` after its first commit is listed here, with its date, what changed, why,
and whether the test months had been opened at that time.

## 1. Age groups (13 Dec 2026)
- **Before:** "applicants over 50 and 50 or younger".
- **After:** applicants aged 50 or more and applicants under 50.
- **Why:** `customer_age` is recorded by decade (10, 20, ..., 90). "Over 50" would keep only the 60+ groups
  (4.3% of applicants in months 0-5), while the paper's two groups (a minority of about a fifth) match
  50 or more (18.8% in months 0-5).
- **When:** after the data check of months 0-5, before any model was trained and before the test months
  were opened.

## Note: extra columns in Variants III and V (13 Dec 2026, not a change)
Variants III and V have two more inputs, `x1` and `x2`, the columns the dataset authors added to create the
separability bias. They are used as inputs like the others.

## 2. Reference period for monitoring (13 Dec 2026)
- **Before:** "the reference period is month 4".
- **After:** the reference period is month 5, for every signal.
- **Why:** the final model is fitted on months 0-4, so its scores on month 4 are in-sample (sharper than on
  new data); comparing new months with them would add a shift that has nothing to do with the data. Month 5
  is the first month the model never saw and the month the threshold is set on. The 4 blocks of month 5 are
  kept as "no change" points.
- **When:** after the validation runs on months 0-4, before the test months were opened.

## 3. Threshold of the monthly-refitted model (13 Dec 2026)
- **Before:** "monthly (refitted at the start of month 7 on months 0-5)", compared "at the operational
  threshold".
- **After:** the refitted model's threshold flags the same share of month-6 applications as the static
  model does (same review budget); month-6 inputs are known at the start of month 7, its labels are not.
- **Why:** after refitting on months 0-5 there is no unseen labelled month left to set a 5% FPR threshold
  on; a fixed review capacity is how banks run in practice.
- **When:** same as above, before the test months were opened.

## 4. Bootstrap (13 Dec 2026)
- Intervals resample frauds and honest applications separately (stratified), 2,000 resamples, because the
  scores compared (TPR, FPR) depend on each group alone.

## 5. Prediction P5 reworded (13 Dec 2026)
- **Before:** "...while the largest input PSI of every block of months 6-7 stays below 0.1".
- **After:** Variant V's TPR change (month 5 to months 6-7) is at least 3 points larger in absolute value
  than Base's, while Variant V's largest input PSI over the blocks of months 6-7 is within 25% of Base's.
- **Why:** a dry run of `scripts/run_test.py` on development months only (months 4-5 relabelled as test,
  no test file read) showed that `velocity_4w` (applications in the last 4 weeks) falls every month, giving
  an input PSI between about 1 and 4.5 from one month to the next. The original wording would fail for that
  reason alone, whatever happens to the model. The new wording tests what was meant: whether input
  monitoring can tell a real change in the model's accuracy (Variant V) from normal drift (Base).
- **Added (reported, not predicted):** the largest input PSI without the four counts that trend over time
  (`velocity_6h`, `velocity_24h`, `velocity_4w`, `zip_count_4w`).
- **When:** before the test months were opened.

## Note added after the test (14 Dec 2026): what deviation 5 changed
Once reworded, P5's second clause
was close to certain to hold: `velocity_4w` dominates the largest input PSI of every version in the same way
(4.13-4.27 over the blocks of months 6-7). The informative comparison is the input PSI without the trending
counts (0.22 for Variant V vs 0.25 for Base), which was reported but not predicted. The dry run that prompted the
rewording was run in the working shell and its output was not saved. P5's verdict is unchanged.
