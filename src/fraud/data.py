"""Loading the prepared BAF files.

Development code reads only `<version>_dev.parquet` (months 0-5). The test files (months 6-7) are read by
`load_test`, which is called only from scripts/run_test.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "data" / "prepared"
VERSIONS = ["Base", "V1", "V2", "V3", "V4", "V5"]
TARGET = "fraud_bool"
CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
# -1 means "missing" in these columns; a negative intended_balcon_amount also means missing
MISSING_MINUS_ONE = ["prev_address_months_count", "current_address_months_count", "credit_risk_score",
                     "bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]


def load_dev(version: str) -> pd.DataFrame:
    return pd.read_parquet(PREPARED / f"{version}_dev.parquet")


def load_test(version: str) -> pd.DataFrame:
    return pd.read_parquet(PREPARED / f"{version}_test.parquet")


def features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (TARGET, "month")]


def older(df: pd.DataFrame) -> np.ndarray:
    """Protected group: applicants aged 50 or more (age is recorded by decade)."""
    return (df["customer_age"] >= 50).to_numpy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Missing codes become NaN (LightGBM handles NaN natively)."""
    out = df.copy()
    for col in MISSING_MINUS_ONE:
        if col in out:
            out[col] = out[col].where(out[col] != -1)
    if "intended_balcon_amount" in out:
        out["intended_balcon_amount"] = out["intended_balcon_amount"].where(
            out["intended_balcon_amount"] >= 0)
    return out
