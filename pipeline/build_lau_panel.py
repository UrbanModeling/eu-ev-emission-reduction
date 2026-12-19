"""LAU panel of modelled fleets, population and national emission factors by year. Output: data/city_panel_lau.csv"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FLEET_CSV = ROOT / "data" / "source" / "result_city.csv"
FACTORS_CSV = ROOT / "data" / "reference" / "country_year_emission_factors.csv"
BOUNDARY_CSV = ROOT / "data" / "boundary" / "eu14_city.csv"
OUT_CSV = ROOT / "data" / "city_panel_lau.csv"


def main() -> None:
    fleet = pd.read_csv(FLEET_CSV)
    factors = pd.read_csv(FACTORS_CSV)
    boundary = pd.read_csv(BOUNDARY_CSV, usecols=["UID", "GISCO_ID"])
    fleet = fleet.rename(columns={"gisco_id": "city", "muni_name": "city_name", "country": "region"})
    fleet["city"] = fleet["city"].astype(str)
    boundary = boundary.rename(columns={"GISCO_ID": "city"})
    boundary["city"] = boundary["city"].astype(str)
    required = ["city", "city_name", "cntr_code", "region", "year", "BEV", "PHEV", "FCEV", "ICEV", "pop", "gdp", "light_sum", "light_mean"]
    missing = set(required) - set(fleet.columns)
    if missing:
        raise ValueError(f"Fleet source misses required columns: {sorted(missing)}")
    if fleet.duplicated(["city", "year"]).any():
        raise ValueError("Fleet source is not unique at GISCO LAU ID x year.")
    out = fleet.merge(factors, on=["region", "year"], how="inner", validate="many_to_one")
    excluded_years = sorted(set(fleet["year"]) - set(out["year"]))
    if excluded_years:
        print(f"Excluding years without emission factors: {excluded_years}")
    out = out.merge(boundary, on="city", how="left", validate="many_to_one")
    if out["UID"].isna().any():
        sample = out.loc[out["UID"].isna(), "city"].head(5).tolist()
        raise ValueError(f"LAU boundary has no UID for {out['UID'].isna().sum()} rows; e.g. {sample}")
    for col in ["BEV", "PHEV", "FCEV", "ICEV", "pop", "gdp", "light_sum", "light_mean"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out[["BEV", "PHEV", "FCEV", "ICEV"]] = out[["BEV", "PHEV", "FCEV", "ICEV"]].fillna(0.0)
    total_fleet = out[["BEV", "PHEV", "FCEV", "ICEV"]].sum(axis=1)
    out["N_EV"] = out[["BEV", "PHEV", "FCEV"]].sum(axis=1)
    out["ev_share"] = np.where(total_fleet > 0, out["N_EV"] / total_fleet, np.nan)
    out["gdp_per_cap"] = np.where(out["pop"] > 0, out["gdp"] / out["pop"], np.nan)
    out["light_per_cap"] = np.where(out["pop"] > 0, out["light_sum"] / out["pop"], np.nan)
    out["light_mean_per_cap"] = np.where(out["pop"] > 0, out["light_mean"] / out["pop"], np.nan)
    out["log_pop"] = np.where(out["pop"] > 0, np.log(out["pop"]), np.nan)
    columns = ["region", "cntr_code", "city", "city_name", "UID", "year", "BEV", "PHEV", "FCEV", "ICEV", "CI_electric", "EF_FUEL", "pop", "gdp", "gdp_per_cap", "light_sum", "light_mean", "light_per_cap", "light_mean_per_cap", "log_pop", "N_EV", "ev_share"]
    out = out[columns].sort_values(["region", "city", "year"])
    out.to_csv(OUT_CSV, index=False, float_format="%.6f")
    print(f"Saved {OUT_CSV}: {len(out):,} LAU-year rows; {out['city'].nunique():,} LAUs.")


if __name__ == "__main__":
    main()
