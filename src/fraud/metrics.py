"""Scores used in the plan: TPR at a fixed FPR, rates at a threshold, fairness, cost, PSI."""
from __future__ import annotations

import numpy as np


def threshold_for_fpr(y: np.ndarray, score: np.ndarray, fpr: float = 0.05) -> float:
    """Score above which `fpr` of the honest applications (y == 0) lie."""
    legit = np.sort(score[y == 0])
    k = int(np.ceil(len(legit) * (1 - fpr)))
    return float(legit[min(k, len(legit) - 1)])


def rates(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    flag = score > threshold
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    pos, neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    return {"tpr": tp / pos if pos else float("nan"), "fpr": fp / neg if neg else float("nan"),
            "alert_rate": float(np.mean(flag)), "tp": tp, "fp": fp, "pos": pos, "neg": neg}


def tpr_at_fpr(y: np.ndarray, score: np.ndarray, fpr: float = 0.05) -> float:
    """Benchmark score: threshold set on these same data (as in the paper)."""
    return rates(y, score, threshold_for_fpr(y, score, fpr))["tpr"]


def predictive_equality(y: np.ndarray, score: np.ndarray, threshold: float, group: np.ndarray) -> dict:
    """Lower FPR divided by higher FPR between the two groups (1 = equal)."""
    a = rates(y[group], score[group], threshold)["fpr"]
    b = rates(y[~group], score[~group], threshold)["fpr"]
    return {"fpr_group": a, "fpr_rest": b, "ratio": min(a, b) / max(a, b) if max(a, b) > 0 else 1.0}


def cost_per_1000(y: np.ndarray, score: np.ndarray, threshold: float, fraud_cost: float) -> float:
    """Missed fraud costs `fraud_cost`, a wrongly refused honest applicant costs 1."""
    r = rates(y, score, threshold)
    missed = r["pos"] - r["tp"]
    return 1000 * (missed * fraud_cost + r["fp"]) / len(y)


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `cur` against `ref`, quantile bins of `ref`."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        # nearly constant column: compare the share of the most common value
        v = np.median(ref)
        p, q = np.mean(ref == v), np.mean(cur == v)
        p, q = np.clip([p, 1 - p], 1e-4, None), np.clip([q, 1 - q], 1e-4, None)
        return float(np.sum((q - p) * np.log(q / p)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))
