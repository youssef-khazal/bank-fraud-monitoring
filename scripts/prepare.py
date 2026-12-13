"""Unpack the BAF files and store each version in two parts (data/prepared/):

  <version>_dev.parquet      months 0-5, with labels: everything used during development
  <version>_test.parquet     months 6-7, with labels: read only by scripts/run_test.py

Splitting the files makes it hard to look at the test labels by accident.

Usage: python scripts/prepare.py "C:/path/to/archive.zip"   (or the folder holding the CSV files)
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "prepared"
VERSIONS = {"Base": "Base.csv", "V1": "Variant I.csv", "V2": "Variant II.csv",
            "V3": "Variant III.csv", "V4": "Variant IV.csv", "V5": "Variant V.csv"}
LAST_DEV_MONTH = 5


def main(source: Path) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for version, csv in VERSIONS.items():
        dev_out = OUT / f"{version}_dev.parquet"
        if dev_out.exists():
            continue
        if not (RAW / csv).exists():
            if source.suffix == ".zip":
                zipfile.ZipFile(source).extract(csv, RAW)
            else:
                (RAW / csv).write_bytes((source / csv).read_bytes())
        d = pd.read_csv(RAW / csv)
        for col in d.select_dtypes("object").columns:
            d[col] = d[col].astype("category")
        d[d["month"] <= LAST_DEV_MONTH].reset_index(drop=True).to_parquet(dev_out)
        d[d["month"] > LAST_DEV_MONTH].reset_index(drop=True).to_parquet(OUT / f"{version}_test.parquet")
        print(version, "done", len(d))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
