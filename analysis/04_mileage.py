"""Observed urban-rural mileage (NO, NL, SE, UK MOT) and the break even city mileage premium.
Outputs: paper/tables/mileage_*.csv, uk_mot_mileage_by_degurba.csv"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data/external"
TAB = ROOT / "paper/tables"
LABEL = {1: "city", 2: "town", 3: "rural"}
pd.set_option("display.width", 200)

ud = pd.read_csv(EXT / "unit_degurba.csv")[["unit", "degurba"]].rename(columns={"unit": "city"})

# ------------------------------------------------------------------ 1. municipal mileage by DEGURBA
rows = []
nor = pd.read_csv(ROOT / "data/nordic_lau_observed.csv")
nor = nor[nor["year"] == 2023].merge(ud, on="city")
for c, label in [("NO", "NO"), ("SE", "SE (county-level)")]:
    g0 = nor[nor["cntr_code"] == c]
    for k, g in g0.groupby("degurba"):
        rows.append({"country": label, "class": LABEL[k], "n": len(g),
                     "km_all": np.average(g["km_all"], weights=g["cars_obs"]),
                     "km_bev": np.average(g["km_bev"], weights=g["BEV_obs"])})
km = pd.read_csv(EXT / "nl/nl_mileage_gemeente_2025.csv")
cars = pd.read_csv(EXT / "obs_fleet_4c.csv")
cars = cars[cars["cntr_code"] == "NL"][["city", "cars"]]
nl = km.merge(cars, on="city").merge(ud, on="city").dropna(subset=["km_all"])
for k, g in nl.groupby("degurba"):
    rows.append({"country": "NL", "class": LABEL[k], "n": len(g), "km_all": np.average(g["km_all"], weights=g["cars"]), "km_bev": np.nan})
obs = pd.DataFrame(rows)
obs.to_csv(TAB / "mileage_by_degurba_observed.csv", index=False, float_format="%.1f")
w = obs.pivot(index="country", columns="class", values="km_all")[["city", "town", "rural"]]
w["rural_vs_city"] = w["rural"] / w["city"]
wb = obs.pivot(index="country", columns="class", values="km_bev")[["city", "town", "rural"]].dropna()
wb["rural_vs_city"] = wb["rural"] / wb["city"]

# ------------------------------------------------------------------ 2. UK MOT
m = pd.read_csv(EXT / "uk/mot2023_mileage_by_area_fuel_age.csv")
a = pd.read_csv(EXT / "uk/postcode_area_degurba.csv", index_col=0)
m = m.merge(a[["city", "town", "rural", "class"]], left_on="postcode_area", right_index=True, how="inner")
m["tot"] = m["mean"] * m["count"]
uk = []
for (f, b), g in m.groupby(["fuel", "age_band"]):
    r = {"fuel": f, "age_band": b, "n": int(g["count"].sum())}
    for k in ["city", "town", "rural"]:
        wt = g["count"] * g[k]
        r[k] = (g["mean"] * wt).sum() / wt.sum()
        h = g[g["class"] == k]
        r[k + "_dominant"] = h["tot"].sum() / h["count"].sum() if len(h) else np.nan
    uk.append(r)
uk = pd.DataFrame(uk)
uk = uk[uk["fuel"].isin(["BEV", "petrol", "diesel", "hybrid"])]
uk["rural_vs_city"] = uk["rural"] / uk["city"]
uk["rural_vs_city_dominant"] = uk["rural_dominant"] / uk["city_dominant"]
uk.to_csv(TAB / "uk_mot_mileage_by_degurba.csv", index=False, float_format="%.2f")

# ------------------------------------------------------------------ 3. sensitivity of the city/rural per-resident ratio
s = pd.read_csv(TAB / "degurba_summary_private.csv", index_col=0)
c5 = ["DK", "NL", "CH", "UK", "FR"]
base = s.loc[c5, "kgcap_ratio_city_rural"]
sens = pd.DataFrame([(base * r).rename(name) for name, r in [
    ("city drives 20% more", 1.20), ("city drives 10% more", 1.10), ("equal (base)", 1.0),
    ("rural +5% (NL observed)", 1 / 1.05), ("rural +9% (NO BEV observed)", 1 / 1.09), ("rural +20%", 1 / 1.20)]])
sens.loc["break-even city premium (%)"] = (1 / base - 1) * 100
sens.to_csv(TAB / "mileage_sensitivity_city_rural.csv", float_format="%.3f")

print("== municipal mileage by DEGURBA, all cars (km)\n", w.round(2).to_string())
print("== BEV mileage by DEGURBA (km)\n", wb.round(2).to_string())
print("== UK MOT mileage by DEGURBA (km/yr)\n", uk[["fuel", "age_band", "n", "city", "town", "rural", "rural_vs_city", "rural_vs_city_dominant"]].round(2).to_string())
print("== city/rural per-resident savings ratio under mileage scenarios\n", sens.round(2).to_string())
