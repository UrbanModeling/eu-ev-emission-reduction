"""UK MOT 2023 test results: mean annual mileage by postcode area, fuel and age band.
Output: data/external/uk/mot2023_mileage_by_area_fuel_age.csv (requires zipfile-deflate64)"""
from pathlib import Path

import numpy as np
import pandas as pd
import zipfile
import zipfile_deflate64  # noqa: F401  (registers Deflate64)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/uk_mot/dft_test_result_2023.zip"
OUT = ROOT / "data/external/uk/mot2023_mileage_by_area_fuel_age.csv"
MI_KM = 1.609344
cols = ["vehicle_id", "test_date", "test_class_id", "test_type", "test_result", "test_mileage", "postcode_area", "fuel_type", "first_use_date"]

parts = []
with zipfile.ZipFile(SRC) as z, z.open("test_result.csv") as f:
    for i, ch in enumerate(pd.read_csv(f, sep="|", usecols=cols, chunksize=2_000_000, dtype={"postcode_area": str, "fuel_type": str},
                                       low_memory=False)):
        ch = ch[(ch["test_class_id"] == 4) & (ch["test_type"] == "NT") & ch["test_result"].isin(["P", "PRS"])]
        ch = ch.dropna(subset=["test_mileage", "first_use_date", "postcode_area"])
        parts.append(ch[["vehicle_id", "test_date", "test_mileage", "postcode_area", "fuel_type", "first_use_date"]])
        print(f"chunk {i}: kept {len(ch):,}", flush=True)
df = pd.concat(parts, ignore_index=True)
df = df.sort_values("test_date").drop_duplicates("vehicle_id", keep="last")
td = pd.to_datetime(df["test_date"], errors="coerce")
fu = pd.to_datetime(df["first_use_date"], errors="coerce")
df["age"] = (td - fu).dt.days / 365.25
df = df[df["age"].between(3, 20) & df["test_mileage"].between(1, 600_000)]
df["km_per_year"] = df["test_mileage"] * MI_KM / df["age"]
df = df[df["km_per_year"] < 80_000]
df["age_band"] = pd.cut(df["age"], [3, 5, 8, 12, 20], right=False, labels=["3-4", "5-7", "8-11", "12-19"])
df["fuel"] = df["fuel_type"].map({"EL": "BEV", "PE": "petrol", "DI": "diesel", "HY": "hybrid", "ED": "hybrid"}).fillna("other")
g = df.groupby(["postcode_area", "fuel", "age_band"], observed=True)["km_per_year"].agg(["count", "mean", "median"]).reset_index()
g.to_csv(OUT, index=False, float_format="%.1f")
print(f"vehicles {len(df):,}; BEV {int((df['fuel'] == 'BEV').sum()):,}; saved {OUT}")
print(df.groupby(["fuel", "age_band"], observed=True)["km_per_year"].agg(["count", "mean"]).round(0).to_string())
