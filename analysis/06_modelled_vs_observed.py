"""Modelled LAU fleets compared with observed fleets, 2023. Output: paper/tables/modelled_vs_observed.csv"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C11 = ["SE", "NO", "DK", "FI", "NL", "CH", "DE", "UK", "FR", "IT", "ES"]
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

cols = ["cntr_code", "city", "year", "BEV", "PHEV", "ICEV", "FCEV", "pop", "E_EV_saved_t"]
m = pd.concat(c[c["cntr_code"].isin(C11) & (c["year"] == 2023)][cols]
              for c in pd.read_csv(ROOT / "data/city_panel_emissions.csv", usecols=cols, chunksize=500_000))
cw = pd.read_csv(ROOT / "data/external/lau_crosswalk.csv")[["gisco_id", "unit"]].rename(columns={"gisco_id": "city"})
m = m.merge(cw, on="city", how="left")
m["unit"] = m["unit"].fillna(m["city"])
m = m.groupby(["cntr_code", "unit"])[["BEV", "PHEV", "ICEV", "FCEV", "E_EV_saved_t"]].sum().reset_index()
m["cars_m"] = m[["BEV", "PHEV", "ICEV", "FCEV"]].sum(axis=1)
m = m.rename(columns={"BEV": "BEV_m", "PHEV": "PHEV_m", "E_EV_saved_t": "sav_m"})

o = pd.read_csv(ROOT / "data/observed_units_2023.csv")[["cntr_code", "unit", "pop", "dens", "BEV", "PHEV", "EV", "cars", "sav_t"]]
d = o.merge(m, on=["cntr_code", "unit"], how="inner")
bev_only = d["cntr_code"].isin(["NO", "IT"])
d["EV_m"] = np.where(bev_only, d["BEV_m"], d["BEV_m"] + d["PHEV_m"])
d["share_o"] = d["EV"] / d["cars"]
d["share_m"] = d["EV_m"] / d["cars_m"]
d["kgcap_o"] = d["sav_t"] / d["pop"]
d["kgcap_m"] = d["sav_m"] / d["pop"]


def top_overlap(a, b, q=0.10):
    k = max(1, int(len(a) * q))
    return len(set(a.nlargest(k).index) & set(b.nlargest(k).index)) / k


rows = []
for c in C11:
    g = d[d["cntr_code"] == c].replace([np.inf, -np.inf], np.nan).dropna(subset=["share_o", "share_m"])
    pos = (g["EV"] > 0) & (g["EV_m"] > 0)
    rel = g["share_m"] / g["share_o"]
    r = {"country": c, "units": len(g),
         "EV_national_model_vs_obs": g["EV_m"].sum() / g["EV"].sum() if c != "ES" else np.nan,
         "cars_national_model_vs_obs": g["cars_m"].sum() / g["cars"].sum() if c != "ES" else np.nan,
         "r_log_EV_count": np.corrcoef(np.log(g.loc[pos, "EV_m"]), np.log(g.loc[pos, "EV"]))[0, 1],
         "r_EV_share": np.corrcoef(g["share_m"], g["share_o"])[0, 1],
         "spearman_EV_share": g["share_m"].rank().corr(g["share_o"].rank()),
         "pct_units_share_within_25pct": ((rel > 0.75) & (rel < 1.25)).mean() * 100,
         "top10_overlap_EV_share": top_overlap(g["share_m"], g["share_o"]) * 100,
         "cv_share_model": g["share_m"].std() / g["share_m"].mean(),
         "cv_share_obs": g["share_o"].std() / g["share_o"].mean(),
         "r_dens_share_model": np.corrcoef(np.log(g["dens"]), g["share_m"])[0, 1],
         "r_dens_share_obs": np.corrcoef(np.log(g["dens"]), g["share_o"])[0, 1],
         "spearman_kgcap": g["kgcap_m"].rank().corr(g["kgcap_o"].rank()) if c != "ES" else np.nan}
    rows.append(r)
res = pd.DataFrame(rows).set_index("country")
res.to_csv(ROOT / "paper/tables/modelled_vs_observed.csv", float_format="%.3f")
print(res.round(2).T.to_string())
