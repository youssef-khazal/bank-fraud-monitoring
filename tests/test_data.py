"""Checks of the cleaning rules (docs/plan.md, data section)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud import data  # noqa: E402


def test_missing_codes_become_nan_and_other_values_stay():
    df = pd.DataFrame({"prev_address_months_count": [-1, 0, 12],
                       "intended_balcon_amount": [-5.2, 0.0, 30.1],
                       "income": [0.1, 0.5, 0.9]})
    out = data.clean(df)
    assert out["prev_address_months_count"].isna().tolist() == [True, False, False]
    assert out["intended_balcon_amount"].isna().tolist() == [True, False, False]
    assert out["income"].tolist() == [0.1, 0.5, 0.9]
    assert df["prev_address_months_count"].tolist() == [-1, 0, 12]  # input not changed


def test_older_group_is_age_50_and_over():
    df = pd.DataFrame({"customer_age": [20, 40, 50, 60, 90]})
    assert data.older(df).tolist() == [False, False, True, True, True]


def test_features_exclude_target_and_month():
    df = pd.DataFrame(columns=["income", "month", "fraud_bool", "device_os"])
    assert data.features(df) == ["income", "device_os"]
