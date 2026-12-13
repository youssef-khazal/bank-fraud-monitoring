"""Analyses added AFTER the test (14 Dec 2026); see docs/post_test.md.

Nothing here changes a committed prediction or verdict. It re-scores the same final models (same data, settings,
seeds and rounds as scripts/run_test.py) and asks questions the test did not ask:
  - retraining compared at the same month-7 alert rate;
  - cost at the same false-positive rate, and at thresholds chosen for cost on month 5;
  - correlations of the monitoring signals with the damage, month by month;
  - share of missing values by month, which PSI ignores;
  - spread of the main Base numbers over model seeds;
  - fairness of both models and group sizes per version.

  python scripts/post_test.py Base      (then V1 ... V5; model scores are cached in data/post_test/)
  python scripts/post_test.py seeds     (Base, LightGBM seeds 1-3)
  python scripts/post_test.py report    (writes results/post_test.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud import data, metrics, models  # noqa: E402
from run_test import PARAMS, ROUNDS, TRENDING_COUNTS, r4, stratified_boot  # noqa: E402

ROOT = data.ROOT
CACHE = ROOT / "data" / "post_test"
OUT = ROOT / "results" / "post_test"
COSTS = [5, 20, 50]


def cached_scores(v: str):
    """Scores of the final models on months 5-7 (static LGBM and LR fitted on 0-4; LGBM refitted on 0-5).
    One model is fitted per call (the remote shell has a time limit); returns None until all three exist."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{v}_scores.parquet"
    if f.exists():
        return pd.read_parquet(f)
    dev, test = data.load_dev(v), data.load_test(v)
    frame = pd.concat([dev[dev["month"] == 5], test], ignore_index=True)
    fits = {"lgbm": lambda: models.fit_lgbm(dev[dev["month"] <= 4], ROUNDS[v], PARAMS),
            "lr": lambda: models.fit_lr(dev[dev["month"] <= 4]),
            "refit": lambda: models.fit_lgbm(dev, ROUNDS[v], PARAMS)}
    for name, fit in fits.items():
        part = CACHE / f"{v}_{name}.npy"
        if not part.exists():
            np.save(part, models.score(fit(), frame))
            print(v, name, "scored; run again")
            return None
    out = pd.DataFrame({"month": frame["month"].to_numpy(), "y": frame[data.TARGET].to_numpy(),
                        "older": data.older(frame)})
    for name in fits:
        out[name] = np.load(CACHE / f"{v}_{name}.npy")
    out.to_parquet(f)
    return out


def cost(y, s, t, c):
    return metrics.cost_per_1000(y, s, t, c)


def best_cost_threshold(y, s, c):
    """Threshold minimising cost on these data (searched over score quantiles)."""
    qs = np.unique(np.quantile(s, np.linspace(0.5, 0.9995, 400)))
    return float(min(qs, key=lambda t: cost(y, s, t, c)))


def run_version(v: str) -> None:
    sc = cached_scores(v)
    if sc is None:
        return
    m5, t = sc[sc["month"] == 5], sc[sc["month"] >= 6]
    m6, m7 = sc[sc["month"] == 6], sc[sc["month"] == 7]
    y5, yt, y7 = m5["y"].to_numpy(), t["y"].to_numpy(), m7["y"].to_numpy()
    thr = metrics.threshold_for_fpr(y5, m5["lgbm"].to_numpy())
    thr_lr = metrics.threshold_for_fpr(y5, m5["lr"].to_numpy())
    res = {"version": v}

    # B1: retraining at the same month-7 alert rate
    s7, r7 = m7["lgbm"].to_numpy(), m7["refit"].to_numpy()
    budget6 = float(np.mean(m6["lgbm"].to_numpy() > thr))
    thr_r6 = float(np.quantile(m6["refit"].to_numpy(), 1 - budget6))
    static7 = metrics.rates(y7, s7, thr)
    as_reported = metrics.rates(y7, r7, thr_r6)
    thr_eq7 = float(np.quantile(r7, 1 - static7["alert_rate"]))
    eq7 = metrics.rates(y7, r7, thr_eq7)
    res["retraining_month7"] = {
        "static": {k: r4(static7[k]) for k in ("tpr", "fpr", "alert_rate")},
        "refit_same_month6_share": {k: r4(as_reported[k]) for k in ("tpr", "fpr", "alert_rate")},
        "refit_same_month7_alert_rate": {k: r4(eq7[k]) for k in ("tpr", "fpr", "alert_rate")},
        "tpr_diff_same_month7_alert_rate": r4(eq7["tpr"] - static7["tpr"]),
        "tpr_diff_same_month7_alert_rate_ci95": stratified_boot(
            lambda i: metrics.rates(y7[i], r7[i], thr_eq7)["tpr"] - metrics.rates(y7[i], s7[i], thr)["tpr"], y7,
            n=1000),
        "benchmark_tpr_month7": {"static": r4(metrics.tpr_at_fpr(y7, s7)), "refit": r4(metrics.tpr_at_fpr(y7, r7))},
    }

    # B2: cost at the same FPR, and at cost-chosen thresholds
    st, lt = t["lgbm"].to_numpy(), t["lr"].to_numpy()
    lr_op = metrics.rates(yt, lt, thr_lr)
    neg = np.sort(st[yt == 0])
    thr_l_at_lr = float(neg[int(np.ceil(len(neg) * (1 - lr_op["fpr"])))])  # LGBM moved to LR's test FPR
    l_at_lr = metrics.rates(yt, st, thr_l_at_lr)
    res["cost"] = {
        "own_month5_threshold": {"lgbm": {f"{c}x": r4(cost(yt, st, thr, c)) for c in COSTS},
                                 "lr": {f"{c}x": r4(cost(yt, lt, thr_lr, c)) for c in COSTS}},
        "lgbm_at_lr_test_fpr": {"fpr": r4(l_at_lr["fpr"]), "tpr": r4(l_at_lr["tpr"]),
                                **{f"{c}x": r4(cost(yt, st, thr_l_at_lr, c)) for c in COSTS}},
        "lr_at_its_test_fpr": {"fpr": r4(lr_op["fpr"]), "tpr": r4(lr_op["tpr"])},
        "threshold_chosen_for_cost_on_month5": {},
    }
    for name, s5, stt in (("lgbm", m5["lgbm"].to_numpy(), st), ("lr", m5["lr"].to_numpy(), lt)):
        d = {}
        for c in COSTS:
            tc = best_cost_threshold(y5, s5, c)
            r = metrics.rates(yt, stt, tc)
            d[f"{c}x"] = {"cost": r4(cost(yt, stt, tc, c)), "fpr": r4(r["fpr"]), "tpr": r4(r["tpr"])}
        res["cost"]["threshold_chosen_for_cost_on_month5"][name] = d

    # S1: fairness of both models, group size and fraud rate by group (months 0-5)
    dev = data.load_dev(v)
    g = data.older(dev)
    grp = t["older"].to_numpy()
    res["fairness"] = {
        "share_aged_50_plus_months0_5": r4(g.mean()),
        "fraud_rate_50_plus_months0_5": r4(dev.loc[g, data.TARGET].mean()),
        "fraud_rate_under_50_months0_5": r4(dev.loc[~g, data.TARGET].mean()),
        "fraud_rate_50_plus_test": r4(yt[grp].mean()), "fraud_rate_under_50_test": r4(yt[~grp].mean()),
        "lgbm": {k: r4(x) for k, x in metrics.predictive_equality(yt, st, thr, grp).items()},
        "lr": {k: r4(x) for k, x in metrics.predictive_equality(yt, lt, thr_lr, grp).items()},
    }

    # S4: share of missing values by month (PSI leaves them out)
    full = pd.concat([dev[dev["month"] == 5], data.load_test(v)], ignore_index=True)
    cl = data.clean(full)
    miss = {}
    for c in data.MISSING_MINUS_ONE + ["intended_balcon_amount"]:
        share = cl[c].isna().groupby(cl["month"]).mean()
        if share.max() > 0.001:
            miss[c] = {int(m): r4(x) for m, x in share.items()}
    res["missing_share_by_month"] = miss
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{v}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["retraining_month7"], indent=1)); print(json.dumps(res["cost"]["lgbm_at_lr_test_fpr"]))


def seeds() -> None:
    """N1: Base LightGBM refitted with other seeds (scores on months 5-7)."""
    dev, test = data.load_dev("Base"), data.load_test("Base")
    fit, m5 = dev[dev["month"] <= 4], dev[dev["month"] == 5]
    y5, yt = m5[data.TARGET].to_numpy(), test[data.TARGET].to_numpy()
    rows = {}
    for seed in (1, 2, 3):
        f = CACHE / f"Base_seed{seed}.json"
        if f.exists():
            rows[seed] = json.loads(f.read_text())
            continue
        m = models.fit_lgbm(fit, ROUNDS["Base"], {**PARAMS, "seed": seed})
        s5, st = models.score(m, m5), models.score(m, test)
        thr = metrics.threshold_for_fpr(y5, s5)
        op = metrics.rates(yt, st, thr)
        rows[seed] = {"benchmark_tpr": r4(metrics.tpr_at_fpr(yt, st)), "operational_tpr": r4(op["tpr"]),
                      "operational_fpr": r4(op["fpr"]),
                      "fpr_ratio_age50": r4(metrics.predictive_equality(yt, st, thr, data.older(test))["ratio"])}
        f.write_text(json.dumps(rows[seed]))
        print(seed, rows[seed])
        return  # one seed per call (time limit of the remote shell)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "seeds_Base.json").write_text(json.dumps(rows, indent=2))
    print(rows)


def report() -> None:
    res = {v: json.loads((OUT / f"{v}.json").read_text()) for v in data.VERSIONS}
    blocks = pd.concat([pd.read_csv(ROOT / "results" / "test" / f"blocks_{v}.csv") for v in data.VERSIONS])
    m5_alert = blocks[blocks["month"] == 5].groupby("version")["alert_rate"].mean()
    blocks["alert_change_vs_m5"] = (blocks["alert_rate"] - blocks["version"].map(m5_alert)).abs()
    blocks["alert_dist_5pct"] = (blocks["alert_rate"] - 0.05).abs()
    a = "abs_d_tpr"
    blocks[a] = blocks["d_tpr"].abs()
    sig = {"input_psi": "input_psi_max", "input_psi_no_counts": "input_psi_max_no_counts",
           "score_psi": "score_psi", "alert_rate_vs_5pct": "alert_dist_5pct",
           "alert_rate_vs_month5": "alert_change_vs_m5"}
    subsets = {"all_72": blocks, "months_6_7_48": blocks[blocks["month"] >= 6],
               "month_6_24": blocks[blocks["month"] == 6], "month_7_24": blocks[blocks["month"] == 7]}
    spear = {k: {n: r4(spearmanr(b[a], b[c]).statistic) for n, c in sig.items()} for k, b in subsets.items()}
    spear["input_psi_vs_month_all_72"] = r4(spearmanr(blocks["month"], blocks["input_psi_max"]).statistic)
    largest_alert = blocks[blocks["month"] >= 6].groupby("version")["alert_rate"].max().map(r4).to_dict()
    out = {"note": "Added after the test (docs/post_test.md). Committed verdicts unchanged.",
           "spearman_abs_tpr_change": spear, "largest_block_alert_rate_months67": largest_alert,
           "by_version": res}
    seeds_f = OUT / "seeds_Base.json"
    if seeds_f.exists():
        out["seeds_Base"] = json.loads(seeds_f.read_text())
    (ROOT / "results" / "post_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(spear, indent=1)); print(largest_alert)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "report":
        report()
    elif arg == "seeds":
        seeds()
    elif arg in data.VERSIONS:
        run_version(arg)
    else:
        sys.exit(__doc__)
