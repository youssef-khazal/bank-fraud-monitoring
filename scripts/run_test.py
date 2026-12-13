"""The test (months 6-7), run once per version after the plan, the deviations and the model choice are
committed. Then `report` checks the predictions.

  python scripts/run_test.py Base      (then V1 ... V5)
  python scripts/run_test.py report

Writes results/test/<version>.json, results/test/blocks_<version>.csv and results/test/summary.json.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud import data, metrics, models  # noqa: E402

ROOT = data.ROOT
OUT = ROOT / "results" / "test"
PARAMS = {"num_leaves": 31}  # c2, docs/model_choice.md
ROUNDS = {"Base": 237, "V1": 386, "V2": 245, "V3": 435, "V4": 229, "V5": 449}
COSTS = [5, 20, 50]
TRENDING_COUNTS = ["velocity_6h", "velocity_24h", "velocity_4w", "zip_count_4w"]
N_BOOT = 2000


def guard() -> str:
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True,
                                    env=env).stdout.strip()
    dirty = run("status", "--porcelain", "--", "src", "scripts", "docs")
    tracked = run("ls-files", "docs/plan.md", "docs/model_choice.md", "docs/deviations.md",
                  "scripts/run_test.py")
    if dirty or len(tracked.splitlines()) < 4:
        sys.exit("Refusing to run: commit the plan, deviations, model choice and code first.\n" + dirty)
    return run("rev-parse", "--short", "HEAD")


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def input_psi(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> dict:
    out = {}
    for c in cols:
        if c in data.CATEGORICAL:
            cats = ref[c].astype(str).unique()
            p = ref[c].astype(str).value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
            q = cur[c].astype(str).value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
            p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
            out[c] = float(np.sum((q - p) * np.log(q / p)))
        else:
            out[c] = metrics.psi(ref[c].to_numpy(dtype=float), cur[c].to_numpy(dtype=float))
    return out


def stratified_boot(fn, y, n=N_BOOT, seed=0):
    """95% interval of fn(index) resampling frauds and honest applications separately."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = [fn(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])) for _ in range(n)]
    return [r4(np.percentile(vals, 2.5)), r4(np.percentile(vals, 97.5))]


def run_version(v: str, commit: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dev, test = data.load_dev(v), data.load_test(v)
    fit, m5 = dev[dev["month"] <= 4], dev[dev["month"] == 5].reset_index(drop=True)
    lgbm = models.fit_lgbm(fit, ROUNDS[v], PARAMS)
    lr = models.fit_lr(fit)
    y5, yt = m5[data.TARGET].to_numpy(), test[data.TARGET].to_numpy()
    s5, st = models.score(lgbm, m5), models.score(lgbm, test)
    l5, lt = models.score(lr, m5), models.score(lr, test)
    thr, thr_lr = metrics.threshold_for_fpr(y5, s5), metrics.threshold_for_fpr(y5, l5)
    grp = data.older(test)
    res = {"version": v, "commit": commit, "test_rows": len(test), "test_frauds": int(yt.sum()),
           "test_fraud_rate": r4(yt.mean()),
           "fraud_rate_by_month": {int(m): r4(g[data.TARGET].mean()) for m, g in test.groupby("month")}}
    for name, s_cal, s_test, t in (("lgbm", s5, st, thr), ("lr", l5, lt, thr_lr)):
        op = metrics.rates(yt, s_test, t)
        res[name] = {
            "month5": {k: r4(x) for k, x in metrics.rates(y5, s_cal, t).items()},
            "operational": {k: r4(x) for k, x in op.items()},
            "operational_by_month": {int(m): {k: r4(x) for k, x in metrics.rates(
                yt[test["month"] == m], s_test[test["month"] == m], t).items()} for m in (6, 7)},
            "benchmark_tpr_at_5fpr": r4(metrics.tpr_at_fpr(yt, s_test)),
            "fairness": {k: r4(x) for k, x in metrics.predictive_equality(yt, s_test, t, grp).items()},
            "cost_per_1000": {f"{c}x": r4(metrics.cost_per_1000(yt, s_test, t, c)) for c in COSTS},
        }
    diff = lambda i: metrics.tpr_at_fpr(yt[i], st[i]) - metrics.tpr_at_fpr(yt[i], lt[i])
    res["benchmark_diff_lgbm_minus_lr"] = r4(diff(np.arange(len(yt))))
    res["benchmark_diff_ci95"] = stratified_boot(diff, yt)
    res["operational_fpr_ci95"] = stratified_boot(lambda i: metrics.rates(yt[i], st[i], thr)["fpr"], yt)

    # monitoring: blocks of months 5-7, reference month 5
    cols = data.features(dev)
    ref = data.clean(m5)
    tpr5 = metrics.rates(y5, s5, thr)["tpr"]
    rng = np.random.default_rng(0)
    rows = []
    for month, frame, s in ((5, m5, s5), (6, test[test["month"] == 6], st[test["month"] == 6]),
                            (7, test[test["month"] == 7], st[test["month"] == 7])):
        frame = frame.reset_index(drop=True)
        order = rng.permutation(len(frame))
        for b, idx in enumerate(np.array_split(order, 4)):
            blk = frame.iloc[idx]
            psis = input_psi(ref, data.clean(blk), cols)
            top = max(psis, key=psis.get)
            rt = metrics.rates(blk[data.TARGET].to_numpy(), s[idx], thr)
            rest = {k: x for k, x in psis.items() if k not in TRENDING_COUNTS}
            rows.append({"version": v, "month": month, "block": b, "input_psi_max": psis[top],
                         "input_psi_top": top, "input_psi_max_no_counts": max(rest.values()),
                         "score_psi": metrics.psi(s5, s[idx]),
                         "alert_rate": rt["alert_rate"], "tpr": rt["tpr"], "fpr": rt["fpr"],
                         "frauds": rt["pos"], "d_tpr": rt["tpr"] - tpr5})
    blocks = pd.DataFrame(rows)
    blocks.to_csv(OUT / f"blocks_{v}.csv", index=False)
    late = blocks[blocks["month"] >= 6]
    res["monitoring"] = {"tpr_month5": r4(tpr5),
                         "max_input_psi_months67": r4(late["input_psi_max"].max()),
                         "max_input_psi_no_counts_months67": r4(late["input_psi_max_no_counts"].max()),
                         "max_score_psi_months67": r4(late["score_psi"].max())}

    # retraining at the start of month 7: refit on months 0-5, same review budget as the static model
    refit = models.fit_lgbm(dev, ROUNDS[v], PARAMS)
    m6, m7 = test["month"] == 6, test["month"] == 7
    budget = float(np.mean(st[m6] > thr))
    s6r, s7r = models.score(refit, test[m6]), models.score(refit, test[m7])
    thr_r = float(np.quantile(s6r, 1 - budget))
    static7, refit7 = metrics.rates(yt[m7], st[m7], thr), metrics.rates(yt[m7], s7r, thr_r)
    y7 = yt[m7]
    st7 = st[m7]
    res["retraining_month7"] = {
        "static": {k: r4(x) for k, x in static7.items()},
        "monthly_refit": {k: r4(x) for k, x in refit7.items()},
        "tpr_diff_refit_minus_static": r4(refit7["tpr"] - static7["tpr"]),
        "tpr_diff_ci95": stratified_boot(lambda i: metrics.rates(y7[i], s7r[i], thr_r)["tpr"]
                                         - metrics.rates(y7[i], st7[i], thr)["tpr"], y7),
    }

    if v == "Base":  # SHAP explanations (LightGBM's built-in contributions)
        booster, fcols = lgbm[1], lgbm[2]
        sample = data.clean(test).sample(20000, random_state=0)
        contrib = booster.predict(sample[fcols], pred_contrib=True)[:, :-1]
        imp = pd.Series(np.abs(contrib).mean(axis=0), index=fcols).sort_values(ascending=False)
        res["shap_mean_abs_top10"] = {k: r4(x) for k, x in imp.head(10).items()}
        flagged = np.flatnonzero((models.score(lgbm, sample) > thr) & (sample[data.TARGET].to_numpy() == 1))
        if len(flagged):
            ex = pd.Series(contrib[flagged[0]], index=fcols)
            res["shap_example_caught_fraud"] = {k: r4(x) for k, x in
                                                ex.reindex(ex.abs().sort_values(ascending=False).index).head(6).items()}
    (OUT / f"{v}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("version", "test_fraud_rate", "monitoring")}, indent=1))
    print("lgbm operational", res["lgbm"]["operational"], "benchmark", res["lgbm"]["benchmark_tpr_at_5fpr"])


def report() -> None:
    res = {v: json.loads((OUT / f"{v}.json").read_text()) for v in data.VERSIONS}
    blocks = pd.concat([pd.read_csv(OUT / f"blocks_{v}.csv") for v in data.VERSIONS])
    b = res["Base"]
    s = {}
    s["P1"] = {"benchmark_tpr": b["lgbm"]["benchmark_tpr_at_5fpr"],
               "held": 0.45 <= b["lgbm"]["benchmark_tpr_at_5fpr"] <= 0.65}
    s["P2"] = {"diff": b["benchmark_diff_lgbm_minus_lr"], "ci95": b["benchmark_diff_ci95"],
               "held": b["benchmark_diff_lgbm_minus_lr"] >= 0.05}
    fpr = b["lgbm"]["operational"]["fpr"]
    s["P3"] = {"operational_fpr": fpr, "ci95": b["operational_fpr_ci95"], "held": 0.035 <= fpr <= 0.065}
    s["P4"] = {**b["lgbm"]["fairness"], "held": b["lgbm"]["fairness"]["ratio"] < 0.5}
    v5 = res["V5"]
    d5 = v5["lgbm"]["operational"]["tpr"] - v5["monitoring"]["tpr_month5"]
    db = b["lgbm"]["operational"]["tpr"] - b["monitoring"]["tpr_month5"]
    p5, pb = v5["monitoring"]["max_input_psi_months67"], b["monitoring"]["max_input_psi_months67"]
    s["P5"] = {"tpr_change_v5": r4(d5), "tpr_change_base": r4(db),
               "max_input_psi_v5": p5, "max_input_psi_base": pb,
               "max_input_psi_no_counts_v5": v5["monitoring"]["max_input_psi_no_counts_months67"],
               "max_input_psi_no_counts_base": b["monitoring"]["max_input_psi_no_counts_months67"],
               "held": abs(d5) - abs(db) >= 0.03 and abs(p5 - pb) <= 0.25 * pb}
    a = blocks["d_tpr"].abs()
    rho_score = spearmanr(a, blocks["score_psi"]).statistic
    rho_input = spearmanr(a, blocks["input_psi_max"]).statistic
    rho_alert = spearmanr(a, (blocks["alert_rate"] - 0.05).abs()).statistic
    s["P6"] = {"spearman_score_psi": r4(rho_score), "spearman_input_psi": r4(rho_input),
               "spearman_alert_rate_change": r4(rho_alert), "blocks": len(blocks),
               "held": bool(rho_score > rho_input)}
    rt = b["retraining_month7"]
    s["P7"] = {"tpr_diff": rt["tpr_diff_refit_minus_static"], "ci95": rt["tpr_diff_ci95"],
               "held": abs(rt["tpr_diff_refit_minus_static"]) < 0.03}
    s["by_version"] = {v: {"test_fraud_rate": r["test_fraud_rate"],
                           "lgbm_benchmark_tpr": r["lgbm"]["benchmark_tpr_at_5fpr"],
                           "lgbm_operational": r["lgbm"]["operational"],
                           "lr_benchmark_tpr": r["lr"]["benchmark_tpr_at_5fpr"],
                           "fpr_ratio_age50": r["lgbm"]["fairness"]["ratio"],
                           "monitoring": r["monitoring"],
                           "refit_tpr_diff_month7": r["retraining_month7"]["tpr_diff_refit_minus_static"]}
                       for v, r in res.items()}
    (OUT / "summary.json").write_text(json.dumps(s, indent=2, default=float))
    print(json.dumps({k: s[k] for k in ("P1", "P2", "P3", "P4", "P5", "P6", "P7")}, indent=1, default=float))


if __name__ == "__main__":
    commit = guard()
    if sys.argv[1] == "report":
        report()
    else:
        run_version(sys.argv[1], commit)
