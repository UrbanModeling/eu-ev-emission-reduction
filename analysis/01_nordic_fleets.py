"""Sweden and Norway: observed municipal fleets and mileage. Outputs: paper/tables/nordic_*.csv, data/nordic_lau_observed.csv"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from lca_params import BASE, ETA_ELE, L, utility_factor  # noqa: E402

NORD = ROOT / "data/nordic"
TAB = ROOT / "paper/tables"
YEARS = range(2013, 2024)

# ---------------------------------------------------------------- model panel
cols = ["cntr_code", "city", "city_name", "year", "BEV", "PHEV", "ICEV", "pop", "CI_consumed", "EF_ICEV", "E_EV_saved_t"]
parts = []
for chunk in pd.read_csv(ROOT / "data/city_panel_emissions.csv", usecols=cols, chunksize=500_000):
    parts.append(chunk[chunk["cntr_code"].isin(["SE", "NO"])])
mod = pd.concat(parts)
mod["code"] = mod["city"].str[3:]

# per-km life-cycle saving of one BEV / PHEV replacing an ICEV, gCO2e/km
cyc = {k: BASE.cycle_g_km(k) for k in ["ICEV", "BEV", "PHEV"]}
uf = mod["year"].map(utility_factor)
mod["d_bev"] = (mod["EF_ICEV"] + cyc["ICEV"]) - (ETA_ELE * mod["CI_consumed"] + cyc["BEV"])
mod["d_phev"] = (mod["EF_ICEV"] + cyc["ICEV"]) - (uf * ETA_ELE * mod["CI_consumed"] + (1 - uf) * mod["EF_ICEV"] + cyc["PHEV"])

# area for density
gdf = gpd.read_file(ROOT / "data/boundary/eu14_city.gpkg")
gdf = gdf[gdf["GISCO_ID"].str[:2].isin(["SE", "NO"])].to_crs(3035)
area = pd.Series(gdf.geometry.area.values / 1e6, index=gdf["GISCO_ID"].values).groupby(level=0).sum()
mod["area_km2"] = mod["city"].map(area)

# ---------------------------------------------------------------- observed fleets
se = pd.read_csv(NORD / "se_fleet_kommun_fuel.csv", dtype=str)
se = se[se["regkom"].notna() & (se["regkom"].str.len() == 4)]
se["n"] = pd.to_numeric(se["itrfslut"], errors="coerce")
se = se.pivot_table(index=["regkom", "ar"], columns="drivmedel_label", values="n", aggfunc="sum").reset_index()
se = se.rename(columns={"regkom": "code", "ar": "year", "El": "BEV_obs", "Laddhybrid": "PHEV_obs", "Totalt": "cars_obs"})
se["year"] = se["year"].astype(int)
se["cntr_code"] = "SE"
se["lan"] = se["code"].str[:2]

no = pd.read_csv(NORD / "no_fleet_kommune_fuel.csv", dtype={"Region": str})
no = no[no["Region"].str.len() == 4]
no = no.groupby(["Region", "Tid", "DrivstoffType_label"])["value"].sum().unstack().reset_index()
no["cars_obs"] = no[["Bensin", "Diesel", "Parafin", "Gass", "El.", "Annet drivstoff"]].sum(axis=1)
no = no.rename(columns={"Region": "code", "Tid": "year", "El.": "BEV_obs", "Annet drivstoff": "other_obs"})
no["PHEV_obs"] = np.nan
no["cntr_code"] = "NO"
no["lan"] = no["code"].str[:2]

obs = pd.concat([se[["cntr_code", "code", "lan", "year", "BEV_obs", "PHEV_obs", "cars_obs"]],
                 no[["cntr_code", "code", "lan", "year", "BEV_obs", "PHEV_obs", "cars_obs", "other_obs"]]])

# ---------------------------------------------------------------- mileage, km/vehicle/yr
# Sweden: national by fuel x county relative to national (no kommun or county x fuel data)
sef = pd.read_csv(NORD / "se_mileage_fuel.csv")
sef = sef.pivot(index="ar", columns="drivm_label", values="mkorstr") * 10
sel = pd.read_csv(NORD / "se_mileage_lan.csv", dtype={"reglan": str})
sel = sel.pivot(index="ar", columns="reglan", values="mkorstr") * 10
se_rel = sel.drop(columns=["t1"]).div(sel["t1"], axis=0)

# Norway: county x fuel, scaled by kommune all-car mileage relative to its county
nkf = pd.read_csv(NORD / "no_mileage_county_fuel.csv", dtype={"Region": str})
nkf = nkf[nkf["ContentsCode"] == "GjsnittKjorelengde"].pivot_table(index=["Region", "Tid"], columns="DrivstoffType_label", values="value")
nkm = pd.read_csv(NORD / "no_mileage_kommune.csv", dtype={"Region": str})
nkm = nkm[(nkm["ContentsCode"] == "GjsnittKjorelengde") & (nkm["Region"].str.len() == 4)]
nkm = nkm.rename(columns={"Region": "code", "Tid": "year", "value": "km_all_kommune"})[["code", "year", "km_all_kommune"]]


def mileage(row_df):
    out = row_df.copy()
    is_se = out["cntr_code"] == "SE"
    # Sweden
    s = out[is_se]
    rel = [se_rel.at[y, l] if (y in se_rel.index and l in se_rel.columns) else np.nan for y, l in zip(s["year"], s["lan"])]
    rel = pd.Series(rel, index=s.index).fillna(1.0)
    yy = s["year"].clip(lower=sef.index.min())
    out.loc[is_se, "km_bev"] = sef["El"].reindex(yy).values * rel.values
    out.loc[is_se, "km_phev"] = sef["Laddhybrid"].reindex(yy).values * rel.values
    out.loc[is_se, "km_all"] = sef["Totalt"].reindex(yy).values * rel.values
    # Norway
    n = out[~is_se].merge(nkm, on=["code", "year"], how="left")
    cty = nkf.reset_index().rename(columns={"Region": "lan", "Tid": "year"})
    n = n.merge(cty[["lan", "year", "Alle typer drivstoff", "Elektrisitet"]], on=["lan", "year"], how="left")
    ratio = (n["km_all_kommune"] / n["Alle typer drivstoff"]).fillna(1.0)
    out.loc[~is_se, "km_bev"] = (n["Elektrisitet"] * ratio).values
    out.loc[~is_se, "km_all"] = n["km_all_kommune"].values
    out.loc[~is_se, "km_phev"] = np.nan
    return out


# ---------------------------------------------------------------- merge
df = mod.merge(obs, on=["cntr_code", "code", "year"], how="left", validate="one_to_one")
df = mileage(df)
df["dens"] = df["pop"] / df["area_km2"]

# BEV-only savings for both countries (comparable); PHEV added for Sweden
df["sav_bev_model"] = df["BEV"] * L * df["d_bev"] / 1e6
df["sav_bev_obsfleet"] = df["BEV_obs"] * L * df["d_bev"] / 1e6
df["sav_bev_obsfull"] = df["BEV_obs"] * df["km_bev"] * df["d_bev"] / 1e6
df["sav_phev_model"] = df["PHEV"] * L * df["d_phev"] / 1e6
df["sav_phev_obsfleet"] = df["PHEV_obs"] * L * df["d_phev"] / 1e6
df["sav_phev_obsfull"] = df["PHEV_obs"] * df["km_phev"] * df["d_phev"] / 1e6

out_cols = ["cntr_code", "city", "city_name", "year", "pop", "area_km2", "dens", "BEV", "PHEV", "ICEV", "BEV_obs", "PHEV_obs",
            "cars_obs", "other_obs", "km_bev", "km_phev", "km_all", "d_bev", "d_phev",
            "sav_bev_model", "sav_bev_obsfleet", "sav_bev_obsfull", "sav_phev_model", "sav_phev_obsfleet", "sav_phev_obsfull"]
df[out_cols].to_csv(ROOT / "data/nordic_lau_observed.csv", index=False, float_format="%.6f")


# ---------------------------------------------------------------- analysis helpers
def top_share(x, q):
    x = np.sort(np.asarray(x.dropna()))[::-1]
    k = max(1, int(np.ceil(len(x) * q)))
    return x[:k].sum() / x.sum()


def gini(x):
    x = np.sort(np.asarray(x.dropna()))
    n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())


rows = []
d23 = df[df["year"] == 2023].copy()
d23["mod_cars"] = d23["BEV"] + d23["PHEV"] + d23["ICEV"]
for c, g in d23.groupby("cntr_code"):
    r = {"country": c, "n_lau": len(g)}
    r["BEV_model_k"] = g["BEV"].sum() / 1e3
    r["BEV_obs_k"] = g["BEV_obs"].sum() / 1e3
    r["PHEV_model_k"] = g["PHEV"].sum() / 1e3
    r["PHEV_obs_k"] = g["PHEV_obs"].sum() / 1e3 if c == "SE" else np.nan
    r["cars_model_k"] = g["mod_cars"].sum() / 1e3
    r["cars_obs_k"] = g["cars_obs"].sum() / 1e3
    ok = (g["BEV"] > 0) & (g["BEV_obs"] > 0)
    r["corr_log_BEV"] = np.corrcoef(np.log(g.loc[ok, "BEV"]), np.log(g.loc[ok, "BEV_obs"]))[0, 1]
    ratio = (g["BEV"] / g["BEV"].sum()) / (g["BEV_obs"] / g["BEV_obs"].sum())
    r["share_ratio_p10"], r["share_ratio_p50"], r["share_ratio_p90"] = ratio.quantile([0.1, 0.5, 0.9]).values
    r["pct_within_25pct"] = ((ratio > 0.75) & (ratio < 1.25)).mean() * 100
    sh_m = g["BEV"] / g["mod_cars"]
    sh_o = g["BEV_obs"] / g["cars_obs"]
    r["bevshare_corr"] = np.corrcoef(sh_m, sh_o)[0, 1]
    r["bevshare_cv_model"] = sh_m.std() / sh_m.mean()
    r["bevshare_cv_obs"] = sh_o.std() / sh_o.mean()
    r["bevshare_p10_obs"], r["bevshare_p90_obs"] = sh_o.quantile([0.1, 0.9]).values * 100
    r["bevshare_p10_model"], r["bevshare_p90_model"] = sh_m.quantile([0.1, 0.9]).values * 100
    r["dens_corr_bevshare_obs"] = np.corrcoef(np.log(g["dens"]), sh_o)[0, 1]
    r["dens_corr_bevshare_model"] = np.corrcoef(np.log(g["dens"]), sh_m)[0, 1]
    r["top10_BEV_model"] = top_share(g["BEV"], 0.10) * 100
    r["top10_BEV_obs"] = top_share(g["BEV_obs"], 0.10) * 100
    r["top10_pop"] = top_share(g["pop"], 0.10) * 100
    r["gini_BEV_model"], r["gini_BEV_obs"], r["gini_pop"] = gini(g["BEV"]), gini(g["BEV_obs"]), gini(g["pop"])
    rows.append(r)
fleet = pd.DataFrame(rows).set_index("country").T
fleet.to_csv(TAB / "nordic_fleet_validation_2023.csv", float_format="%.4f")

# national time series
ts = df.groupby(["cntr_code", "year"])[["BEV", "BEV_obs", "PHEV", "PHEV_obs"]].sum(min_count=1).reset_index()
ts["BEV_ratio"] = ts["BEV"] / ts["BEV_obs"]
ts["PHEV_ratio"] = np.where(ts["cntr_code"] == "SE", ts["PHEV"] / ts["PHEV_obs"], np.nan)
ts.to_csv(TAB / "nordic_fleet_national_ts.csv", index=False, float_format="%.4f")

# yearly cross-sectional fit (SE codes stable; NO codes valid 2020-2023 only)
fit = []
for (c, y), g in df.groupby(["cntr_code", "year"]):
    ok = (g["BEV"] > 0) & (g["BEV_obs"] > 0)
    if ok.sum() < 50:
        continue
    fit.append({"country": c, "year": y, "n": int(ok.sum()),
                "corr_log_BEV": np.corrcoef(np.log(g.loc[ok, "BEV"]), np.log(g.loc[ok, "BEV_obs"]))[0, 1],
                "corr_bevshare": np.corrcoef(g.loc[ok, "BEV"] / (g.loc[ok, "BEV"] + g.loc[ok, "PHEV"] + g.loc[ok, "ICEV"]),
                                             g.loc[ok, "BEV_obs"] / g.loc[ok, "cars_obs"])[0, 1]})
pd.DataFrame(fit).to_csv(TAB / "nordic_fleet_fit_by_year.csv", index=False, float_format="%.4f")

# mileage summary
mil = []
for c, g in d23.groupby("cntr_code"):
    w = g["pop"]
    mil.append({"country": c,
                "km_all_mean": np.average(g["km_all"], weights=w),
                "km_all_p10": g["km_all"].quantile(0.1), "km_all_p90": g["km_all"].quantile(0.9),
                "km_bev_mean": np.average(g["km_bev"], weights=g["BEV_obs"]),
                "km_bev_p10": g["km_bev"].quantile(0.1), "km_bev_p90": g["km_bev"].quantile(0.9),
                "km_bev_min": g["km_bev"].min(), "km_bev_max": g["km_bev"].max(),
                "corr_logdens_km_all": np.corrcoef(np.log(g["dens"]), g["km_all"])[0, 1]})
pd.DataFrame(mil).to_csv(TAB / "nordic_mileage_2023.csv", index=False, float_format="%.4f")

# national mileage by fuel over time
nat_fuel = pd.concat([
    sef[["Totalt", "Bensin", "Diesel", "El", "Laddhybrid"]].rename(columns={"Totalt": "all", "Bensin": "petrol", "Diesel": "diesel", "El": "BEV", "Laddhybrid": "PHEV"}).assign(country="SE"),
    nkf.loc["0"][["Alle typer drivstoff", "Bensin", "Diesel", "Elektrisitet", "Bensin hybrid, ladbar"]]
       .rename(columns={"Alle typer drivstoff": "all", "Bensin": "petrol", "Diesel": "diesel", "Elektrisitet": "BEV", "Bensin hybrid, ladbar": "PHEV"}).assign(country="NO"),
]).rename_axis("year").reset_index()
nat_fuel.to_csv(TAB / "nordic_mileage_by_fuel.csv", index=False, float_format="%.0f")

# ---------------------------------------------------------------- savings
sav = []
for c, g in d23.groupby("cntr_code"):
    for v in ["model", "obsfleet", "obsfull"]:
        tot_bev = g[f"sav_bev_{v}"].sum()
        tot_phev = g[f"sav_phev_{v}"].sum(min_count=1)
        n_bev = g["BEV" if v == "model" else "BEV_obs"].sum()
        per = g[f"sav_bev_{v}"] / g["BEV" if v == "model" else "BEV_obs"]
        tot_lau = g[f"sav_bev_{v}"] + (g[f"sav_phev_{v}"].fillna(0) if c == "SE" else 0)
        sav.append({"country": c, "variant": v,
                    "BEV_Mt": tot_bev / 1e6, "PHEV_Mt": tot_phev / 1e6 if pd.notna(tot_phev) else np.nan,
                    "per_BEV_t": tot_bev / n_bev,
                    "per_BEV_p10": per.quantile(0.1), "per_BEV_p90": per.quantile(0.9),
                    "per_BEV_cv": per.std() / per.mean(),
                    "top1_share": top_share(tot_lau, 0.01) * 100, "top10_share": top_share(tot_lau, 0.10) * 100})
sav = pd.DataFrame(sav)
sav.to_csv(TAB / "nordic_savings_2023.csv", index=False, float_format="%.4f")

# rank agreement of LAU totals and per-capita savings, model vs observed
rank = []
for c, g in d23.groupby("cntr_code"):
    a = g["sav_bev_model"]
    b = g["sav_bev_obsfull"]
    rank.append({"country": c,
                 "spearman_total": a.rank().corr(b.rank()),
                 "spearman_per_cap": (a / g["pop"]).rank().corr((b / g["pop"]).rank()),
                 "top10pct_overlap_total": len(set(a.nlargest(int(len(g) * 0.1)).index) & set(b.nlargest(int(len(g) * 0.1)).index)) / int(len(g) * 0.1),
                 "top10pct_overlap_per_cap": len(set((a / g["pop"]).nlargest(int(len(g) * 0.1)).index) & set((b / g["pop"]).nlargest(int(len(g) * 0.1)).index)) / int(len(g) * 0.1)})
pd.DataFrame(rank).to_csv(TAB / "nordic_rank_agreement_2023.csv", index=False, float_format="%.4f")

# variance decomposition of log per-BEV savings across SE+NO LAUs
vd = []
for v, n in [("model", "BEV"), ("obsfleet", "BEV_obs"), ("obsfull", "BEV_obs")]:
    x = d23[[f"sav_bev_{v}", n, "cntr_code", "pop"]].copy()
    x["y"] = np.log(x[f"sav_bev_{v}"] / x[n])
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    tot = x["y"].var(ddof=0)
    between = x.groupby("cntr_code")["y"].transform("mean").var(ddof=0)
    vd.append({"variant": v, "between_country_share": between / tot, "sd_log_per_BEV": np.sqrt(tot),
               "within_sd_SE": x.loc[x.cntr_code == "SE", "y"].std(ddof=0), "within_sd_NO": x.loc[x.cntr_code == "NO", "y"].std(ddof=0)})
pd.DataFrame(vd).to_csv(TAB / "nordic_variance_2023.csv", index=False, float_format="%.4f")

# per-capita savings vs density, observed
dens = []
for c, g in d23.groupby("cntr_code"):
    g = g.copy()
    g["dq"] = pd.qcut(np.log(g["dens"]), 5, labels=["Q1 sparse", "Q2", "Q3", "Q4", "Q5 dense"])
    tot_obs = g["sav_bev_obsfull"] + (g["sav_phev_obsfull"].fillna(0) if c == "SE" else 0)
    tot_mod = g["sav_bev_model"] + (g["sav_phev_model"] if c == "SE" else 0)
    g["tot_obs"], g["tot_mod"] = tot_obs, tot_mod
    q = g.groupby("dq", observed=True).agg(pop=("pop", "sum"), tot_obs=("tot_obs", "sum"), tot_mod=("tot_mod", "sum"),
                                           BEV_obs=("BEV_obs", "sum"), cars_obs=("cars_obs", "sum"), BEV=("BEV", "sum"),
                                           km_bev=("km_bev", "median"), km_all=("km_all", "median"))
    q["kg_per_cap_obs"] = q["tot_obs"] / q["pop"] * 1e3
    q["kg_per_cap_model"] = q["tot_mod"] / q["pop"] * 1e3
    q["bev_per_1000_obs"] = q["BEV_obs"] / q["pop"] * 1e3
    q["bev_per_1000_model"] = q["BEV"] / q["pop"] * 1e3
    q["bev_share_obs"] = q["BEV_obs"] / q["cars_obs"] * 100
    q["country"] = c
    dens.append(q.reset_index())
pd.concat(dens).to_csv(TAB / "nordic_density_quintiles_2023.csv", index=False, float_format="%.3f")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
print("== fleet validation 2023\n", fleet.round(3).to_string())
print("== national ts\n", ts.round(3).to_string())
print("== fit by year\n", pd.DataFrame(fit).round(3).to_string())
print("== mileage by fuel\n", nat_fuel.round(0).to_string())
print("== mileage 2023\n", pd.DataFrame(mil).round(3).to_string())
print("== savings 2023\n", sav.round(3).to_string())
print("== rank agreement\n", pd.DataFrame(rank).round(3).to_string())
print("== variance\n", pd.DataFrame(vd).round(3).to_string())
print("== density quintiles\n", pd.concat(dens).round(2).to_string())
