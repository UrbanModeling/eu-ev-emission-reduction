"""Cross section of observed EV fleets in 11 countries, 2023: adoption, savings, regressions, Shapley R2.

Flags
  --private  private keepers in DK, NL, CH, UK, FR; all keepers elsewhere
  --gridded  gridded GDP per capita instead of official income (robustness)
Outputs: paper/tables/cross_section_*.csv, data/observed_units_2023[_private].csv"""
import itertools
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyfixest as pf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from lca_params import BASE, ETA_ELE, L, utility_factor  # noqa: E402

TAB = ROOT / "paper/tables"
EXT = ROOT / "data/external"
C6 = ["SE", "NO", "DK", "FI", "NL", "CH", "DE", "UK", "FR", "IT", "ES"]  # DE at Kreis level
PRIVATE = "--private" in sys.argv  # DK, NL, CH, UK, FR: private keepers; the other countries have no split
SFX = "_private" if PRIVATE else ""
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

# ------------------------------------------------------------------ covariates per LAU, 2023
cols = ["cntr_code", "city", "year", "pop", "gdp_per_cap", "HDD", "n_points_cum", "CI_consumed", "EF_ICEV"]
lau = pd.concat(c[c["cntr_code"].isin(C6) & (c["year"] == 2023)][cols] for c in
                pd.read_csv(ROOT / "data/city_panel_augmented.csv", usecols=cols, chunksize=500_000))
gdf = gpd.read_file(ROOT / "data/boundary/eu14_city.gpkg")
gdf = gdf[gdf["GISCO_ID"].str[:2].isin(C6)].to_crs(3035)
area = pd.Series(gdf.geometry.area.values / 1e6, index=gdf["GISCO_ID"].values).groupby(level=0).sum()
lau["area_km2"] = lau["city"].map(area)
lau["gdp"] = lau["gdp_per_cap"] * lau["pop"]
cw = pd.read_csv(EXT / "lau_crosswalk.csv")[["gisco_id", "unit"]].rename(columns={"gisco_id": "city"})
lau = lau.merge(cw, on="city", how="left")
lau["unit"] = lau["unit"].fillna(lau["city"])
lau["HDDxpop"] = lau["HDD"] * lau["pop"]
units = lau.groupby(["cntr_code", "unit"]).agg(pop=("pop", "sum"), area_km2=("area_km2", "sum"), gdp=("gdp", "sum"),
                                               HDDxpop=("HDDxpop", "sum"), chargers=("n_points_cum", "sum"),
                                               CI_consumed=("CI_consumed", "first"), EF_ICEV=("EF_ICEV", "first")).reset_index()
units["HDD"] = units["HDDxpop"] / units["pop"]
units["gdp_per_cap"] = units["gdp"] / units["pop"]
units["dens"] = units["pop"] / units["area_km2"]

# per-km life-cycle savings, national 2023
cyc = {k: BASE.cycle_g_km(k) for k in ["ICEV", "BEV", "PHEV"]}
uf = utility_factor(2023)
units["d_bev"] = units["EF_ICEV"] + cyc["ICEV"] - (ETA_ELE * units["CI_consumed"] + cyc["BEV"])
units["d_phev"] = units["EF_ICEV"] + cyc["ICEV"] - (uf * ETA_ELE * units["CI_consumed"] + (1 - uf) * units["EF_ICEV"] + cyc["PHEV"])

# ------------------------------------------------------------------ observed fleets
obs4 = pd.read_csv(EXT / "obs_fleet_4c.csv")
fi_year = obs4.loc[obs4["cntr_code"] == "FI", "year"].max()
obs4 = obs4[(obs4["year"] == 2023) | ((obs4["cntr_code"] == "FI") & (obs4["year"] == fi_year))]
if PRIVATE:
    has = obs4["cars_priv"].notna()
    for k in ["BEV", "PHEV", "EV", "cars"]:
        obs4.loc[has, k] = obs4.loc[has, k + "_priv"]
obs4 = obs4.rename(columns={"city": "unit"})[["cntr_code", "unit", "BEV", "PHEV", "EV", "cars"]]
obs4["km_bev"] = L
obs4["km_phev"] = L
nor = pd.read_csv(ROOT / "data/nordic_lau_observed.csv")
nor = nor[nor["year"] == 2023].drop(columns=["BEV", "PHEV"]).rename(columns={"city": "unit", "BEV_obs": "BEV", "PHEV_obs": "PHEV", "cars_obs": "cars"})
nor["EV"] = nor["BEV"] + nor["PHEV"].fillna(0)
obs = pd.concat([obs4, nor[["cntr_code", "unit", "BEV", "PHEV", "EV", "cars", "km_bev", "km_phev"]]], ignore_index=True)

u = units.merge(obs, on=["cntr_code", "unit"], how="inner")
u = u[(u["cars"] > 0) & (u["pop"] > 0) & (u["area_km2"] > 0)].copy()
u["sav_t"] = u["BEV"] * u["km_bev"] * u["d_bev"] / 1e6 + (u["PHEV"] * u["km_phev"] * u["d_phev"] / 1e6).fillna(0)
u["EV_share"] = u["EV"] / u["cars"]
u["cars_per_cap"] = u["cars"] / u["pop"]
u["kg_per_cap"] = u["sav_t"] / u["pop"] * 1e3
u["chargers_per_1k_cars"] = u["chargers"] / u["cars"] * 1e3
u["log_EV_share"] = np.log(u["EV_share"].where(u["EV_share"] > 0))
u["log_dens"] = np.log(u["dens"])
u["log_gdp_pc"] = np.log(u["gdp_per_cap"])
# official municipal income (pipeline/build_income.py); measures differ by country, so only used within countries
inc = pd.read_csv(ROOT / "data/income/income_units.csv")[["cntr_code", "unit", "income"]]
u = u.merge(inc, on=["cntr_code", "unit"], how="left")
u["log_income"] = np.log(u["income"])
u["log_chargers"] = np.log1p(u["chargers_per_1k_cars"])
u["HDD_k"] = u["HDD"] / 1e3
u.to_csv(ROOT / f"data/observed_units_2023{SFX}.csv", index=False, float_format="%.6f")


def top_share(x, q):
    x = np.sort(np.asarray(x.dropna()))[::-1]
    return x[: max(1, int(np.ceil(len(x) * q)))].sum() / x.sum()


# ------------------------------------------------------------------ 1. descriptive by country
desc = []
for c in C6:
    g = u[u["cntr_code"] == c]
    q = pd.qcut(g["log_dens"], 5, labels=False)
    by = g.groupby(q).agg(EV=("EV", "sum"), cars=("cars", "sum"), sav=("sav_t", "sum"), pop=("pop", "sum"), carcap=("cars_per_cap", "median"))
    desc.append({
        "country": c, "n_units": len(g), "year": int(fi_year) if c == "FI" else 2023,
        "EV_k": g["EV"].sum() / 1e3, "EV_share_nat": g["EV"].sum() / g["cars"].sum() * 100,
        "BEV_of_EV": g["BEV"].sum() / g["EV"].sum() * 100 if c not in ("NO", "IT", "ES") else np.nan,
        "EV_share_p10": g["EV_share"].quantile(.1) * 100, "EV_share_p50": g["EV_share"].median() * 100,
        "EV_share_p90": g["EV_share"].quantile(.9) * 100,
        "Mt": g["sav_t"].sum() / 1e6, "kg_per_cap_nat": g["sav_t"].sum() / g["pop"].sum() * 1e3,
        "EVshare_Q1": by["EV"].iloc[0] / by["cars"].iloc[0] * 100, "EVshare_Q5": by["EV"].iloc[-1] / by["cars"].iloc[-1] * 100,
        "kgcap_Q1": by["sav"].iloc[0] / by["pop"].iloc[0] * 1e3, "kgcap_Q5": by["sav"].iloc[-1] / by["pop"].iloc[-1] * 1e3,
        "carcap_Q1": by["carcap"].iloc[0], "carcap_Q5": by["carcap"].iloc[-1],
        "top10_EV": top_share(g["EV"], .1) * 100, "top10_pop": top_share(g["pop"], .1) * 100,
        "top1_EV": top_share(g["EV"], .01) * 100, "top1_pop": top_share(g["pop"], .01) * 100,
    })
desc = pd.DataFrame(desc)
desc["EVshare_ratio_Q5_Q1"] = desc["EVshare_Q5"] / desc["EVshare_Q1"]
desc["kgcap_ratio_Q5_Q1"] = desc["kgcap_Q5"] / desc["kgcap_Q1"]
desc.to_csv(TAB / f"cross_section_descriptive{SFX}.csv", index=False, float_format="%.3f")

# ------------------------------------------------------------------ 2. correlates and regressions
GRIDDED = "--gridded" in sys.argv  # robustness: gridded GDP per capita instead of official income
if GRIDDED:
    SFX += "_gridded"
INCOME = "log_gdp_pc" if GRIDDED else "log_income"
X = ["log_dens", INCOME, "log_chargers", "HDD_k"]
LABEL = {"log_dens": "ln density", "log_gdp_pc": "ln GDP/cap (gridded)", "log_income": "ln income (official)",
         "log_chargers": "ln(1+chargers/1k cars)", "HDD_k": "HDD (1,000)"}
d = u.replace([np.inf, -np.inf], np.nan).dropna(subset=X + ["log_EV_share"]).copy()
print("units in regressions:", d.groupby("cntr_code").size().to_dict(), "of", u.groupby("cntr_code").size().to_dict())
corr, reg, shap = [], [], []


def r2(g, dep, xs):
    if not xs:
        return 0.0
    A = np.column_stack([np.ones(len(g))] + [g[x] for x in xs])
    b, *_ = np.linalg.lstsq(A, g[dep], rcond=None)
    return 1 - (g[dep] - A @ b).var() / g[dep].var()


for c in C6:
    g = d[d["cntr_code"] == c].copy()
    if len(g) < 30:  # no income data
        print(f"skip {c}: {len(g)} units with complete covariates")
        continue
    for v in X:
        corr.append({"country": c, "var": LABEL[v], "r": np.corrcoef(g[v], g["log_EV_share"])[0, 1]})
    for v in X + ["log_EV_share"]:
        g[v + "_z"] = (g[v] - g[v].mean()) / g[v].std()
    m = pf.feols("log_EV_share_z ~ " + " + ".join(v + "_z" for v in X), data=g, vcov="hetero")
    t = m.tidy()
    for v in X:
        reg.append({"country": c, "var": LABEL[v], "beta_std": t.loc[v + "_z", "Estimate"], "se": t.loc[v + "_z", "Std. Error"],
                    "p": t.loc[v + "_z", "Pr(>|t|)"], "r2": m._r2, "n": m._N})
    for v in X:
        others = [o for o in X if o != v]
        val = sum(math.factorial(k) * math.factorial(len(X) - k - 1) / math.factorial(len(X)) *
                  (r2(g, "log_EV_share", list(S) + [v]) - r2(g, "log_EV_share", list(S)))
                  for k in range(len(others) + 1) for S in itertools.combinations(others, k))
        shap.append({"country": c, "var": LABEL[v], "shapley_r2": val})
corr = pd.DataFrame(corr).pivot(index="var", columns="country", values="r").reindex(columns=C6)
reg = pd.DataFrame(reg)
reg_w = reg.pivot(index="var", columns="country", values="beta_std").reindex(columns=C6)
r2s = reg.groupby("country")[["r2", "n"]].first().T.reindex(columns=C6)
shap = pd.DataFrame(shap).pivot(index="var", columns="country", values="shapley_r2").reindex(columns=C6)
corr.to_csv(TAB / f"cross_section_correlations{SFX}.csv", float_format="%.3f")
reg.to_csv(TAB / f"cross_section_regressions{SFX}.csv", index=False, float_format="%.4f")
shap.to_csv(TAB / f"cross_section_shapley{SFX}.csv", float_format="%.4f")

# pooled with country FE, population-weighted and unweighted
pool = []
dz = d.copy()
for v in X + ["log_EV_share"]:
    dz[v + "_z"] = (dz[v] - dz[v].mean()) / dz[v].std()
for w in [None, "pop"]:
    m = pf.feols("log_EV_share_z ~ " + " + ".join(v + "_z" for v in X) + " | cntr_code", data=dz, vcov={"CRV1": "cntr_code"} if False else "hetero",
                 weights=w)
    t = m.tidy()
    for v in X:
        pool.append({"weights": w or "none", "var": LABEL[v], "beta_std": t.loc[v + "_z", "Estimate"], "se": t.loc[v + "_z", "Std. Error"],
                     "p": t.loc[v + "_z", "Pr(>|t|)"], "r2_within": m._r2_within, "n": m._N})
pool = pd.DataFrame(pool)
pool.to_csv(TAB / f"cross_section_pooled{SFX}.csv", index=False, float_format="%.4f")

# ------------------------------------------------------------------ 3. urban-rural gap over time (DK, FR, UK, SE; NO 2020+)
o4 = pd.read_csv(EXT / "obs_fleet_4c.csv").rename(columns={"city": "unit"})
o4 = o4[o4["cntr_code"].isin(["DK", "FR", "UK", "CH"])]
if PRIVATE:
    o4["EV"], o4["cars"] = o4["EV_priv"], o4["cars_priv"]
o4 = o4[["cntr_code", "unit", "year", "EV", "cars"]]
nn = pd.read_csv(ROOT / "data/nordic_lau_observed.csv").rename(columns={"city": "unit", "cars_obs": "cars"})
nn["EV"] = nn["BEV_obs"] + nn["PHEV_obs"].fillna(0)
nn = nn[(nn["cntr_code"] == "SE") | (nn["year"] >= 2020)][["cntr_code", "unit", "year", "EV", "cars"]]
ts = pd.concat([o4, nn])
dq = u[["cntr_code", "unit", "log_dens"]].copy()
dq["dq"] = dq.groupby("cntr_code")["log_dens"].transform(lambda s: pd.qcut(s, 5, labels=False))
ts = ts.merge(dq[["cntr_code", "unit", "dq"]], on=["cntr_code", "unit"], how="inner")
gq = ts.groupby(["cntr_code", "year", "dq"])[["EV", "cars"]].sum()
gq["share"] = gq["EV"] / gq["cars"] * 100
gq = gq["share"].unstack("dq")
gap = pd.DataFrame({"Q1": gq[0], "Q5": gq[4], "ratio": gq[4] / gq[0], "diff_pp": gq[4] - gq[0]}).reset_index()
gap = gap[gap["year"].between(2015, 2025) & (gap["Q5"] > 0.2)]
gap.to_csv(TAB / f"cross_section_urban_rural_gap_ts{SFX}.csv", index=False, float_format="%.3f")

print("== descriptive\n", desc.round(2).T.to_string())
print("== correlations with ln EV share\n", corr.round(2).to_string())
print("== standardized betas\n", reg_w.round(2).to_string(), "\n", r2s.round(2).to_string())
print("== Shapley R2\n", shap.round(3).to_string())
print("== pooled (country FE)\n", pool.round(3).to_string())
print("== urban-rural gap\n", gap.round(2).to_string())
