"""Model choices on the validation month (fit months 0-3, score month 4). Never reads the test files.

Usage:
  python scripts/validate.py lr   [--version Base]
  python scripts/validate.py lgbm --config c1 [--version Base]
Appends one line per run to results/validation.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud import data, metrics, models  # noqa: E402

CONFIGS = {
    "c1": {},
    "c2": {"num_leaves": 31},
    "c3": {"num_leaves": 127, "min_child_samples": 200},
    "c4": {"scale_pos_weight": 10.0},
    "c5": {"learning_rate": 0.02},
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["lr", "lgbm"])
    ap.add_argument("--config", default="c1")
    ap.add_argument("--version", default="Base")
    a = ap.parse_args()
    t0 = time.time()
    dev = data.load_dev(a.version)
    fit, val = dev[dev["month"] <= 3], dev[dev["month"] == 4]
    row = {"version": a.version, "model": a.model}
    if a.model == "lr":
        model = models.fit_lr(fit)
    else:
        params = CONFIGS[a.config]
        rounds = models.best_rounds(fit, val, params)
        model = models.fit_lgbm(fit, rounds, params)
        row.update({"config": a.config, "params": params, "rounds": rounds})
    y, s = val[data.TARGET].to_numpy(), models.score(model, val)
    thr = metrics.threshold_for_fpr(y, s)
    row.update({
        "val_tpr_at_5fpr": round(metrics.tpr_at_fpr(y, s), 4),
        "val_auc": round(float(roc_auc_score(y, s)), 4),
        "val_fpr_ratio_age50": round(metrics.predictive_equality(y, s, thr, data.older(val))["ratio"], 3),
        "seconds": round(time.time() - t0),
    })
    out = data.ROOT / "results" / "validation.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))
