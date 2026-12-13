"""Checks of the scores on small hand-made cases."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud import metrics  # noqa: E402


def test_threshold_flags_at_most_the_target_share_of_honest_applications():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.02).astype(int)
    score = rng.random(20_000) + y
    t = metrics.threshold_for_fpr(y, score, 0.05)
    fpr = metrics.rates(y, score, t)["fpr"]
    assert 0.049 <= fpr <= 0.05


def test_rates_count_flags_strictly_above_threshold():
    y = np.array([1, 1, 0, 0, 0])
    score = np.array([0.9, 0.5, 0.5, 0.8, 0.1])
    r = metrics.rates(y, score, 0.5)
    assert (r["tp"], r["fp"], r["pos"], r["neg"]) == (1, 1, 2, 3)
    assert r["tpr"] == 0.5 and r["fpr"] == pytest.approx(1 / 3) and r["alert_rate"] == 0.4


def test_perfect_model_catches_every_fraud():
    y = np.array([0] * 95 + [1] * 5)
    score = y.astype(float)
    assert metrics.tpr_at_fpr(y, score, 0.05) == 1.0


def test_predictive_equality_is_lower_fpr_over_higher():
    y = np.zeros(8, dtype=int)
    score = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=float)
    group = np.array([True] * 4 + [False] * 4)
    pe = metrics.predictive_equality(y, score, 0.5, group)
    assert pe["fpr_group"] == 0.5 and pe["fpr_rest"] == 0.25 and pe["ratio"] == 0.5


def test_cost_counts_missed_frauds_and_wrong_refusals():
    y = np.array([1, 1, 0, 0])
    score = np.array([0.9, 0.1, 0.9, 0.1])
    # one missed fraud at cost 20, one honest applicant refused at cost 1, over 4 applications
    assert metrics.cost_per_1000(y, score, 0.5, 20) == pytest.approx(1000 * 21 / 4)


def test_psi_is_zero_for_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=50_000)
    assert metrics.psi(ref, rng.normal(size=50_000)) < 0.01
    small, large = metrics.psi(ref, rng.normal(0.2, size=50_000)), metrics.psi(ref, rng.normal(1, size=50_000))
    assert 0 < small < large


def test_psi_ignores_missing_values_and_handles_constant_columns():
    ref = np.array([0.0] * 990 + [1.0] * 10 + [np.nan] * 50)
    assert metrics.psi(ref, ref.copy()) == pytest.approx(0, abs=1e-9)
    assert metrics.psi(ref, np.array([0.0] * 500 + [1.0] * 500)) > 0.5
