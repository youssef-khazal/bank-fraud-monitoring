"""Data check run before the plan (13 Dec 2026). Looks at the inputs of all months but at the labels of
months 0-5 only: the labels of months 6-7 (test) stay unopened until the plan is committed.

Usage: python scripts/explore.py [Base]
"""
import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Base"
    d = pd.read_csv(RAW / f"{name}.csv")
    print(name, d.shape)
    print("columns:", list(d.columns))
    print("rows per month:", d["month"].value_counts().sort_index().to_dict())
    dev = d[d["month"] <= 5]
    print(f"fraud rate months 0-5: {dev['fraud_bool'].mean():.4f} ({int(dev['fraud_bool'].sum())} frauds)")
    print("categories:", {c: d[c].nunique() for c in d.select_dtypes("object").columns})
    print("values coded -1:", {c: int((d[c] == -1).sum()) for c in d.columns
                               if d[c].dtype != object and (d[c] == -1).any()})
