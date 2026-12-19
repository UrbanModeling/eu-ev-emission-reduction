"""Net life cycle savings per km and per EV by LAU and country.
Outputs: data/city_panel_emissions.csv, data/national_emissions.csv"""
import numpy as np
import pandas as pd

from lca_params import BASE, CI_H2, ETA_ELE, H_CONS, L, ROOT, WLTP_CORR, icev_only_factors, load_td_losses, utility_factor

IN_CSV = ROOT / "data/city_panel_lau.csv"
OUT_CSV = ROOT / "data/city_panel_emissions.csv"
NAT_CSV = ROOT / "data/national_emissions.csv"
KINDS = ["ICEV", "BEV", "PHEV", "FCEV"]

df = pd.read_csv(IN_CSV, dtype={"year": int})
print(f"Rows: {len(df):,}", flush=True)

td = load_td_losses()
missing = set(df["region"]) - set(td.index)
if missing:
    raise ValueError(f"No T&D loss for {sorted(missing)}")
df["CI_consumed"] = df["CI_electric"] / (1 - df["region"].map(td))

# Pre-2017 EF_FUEL is scaled to the post-2017 level, then plug-in cars are removed.
df["EF_FUEL_raw"] = df["EF_FUEL"]
df.loc[df["year"] <= 2016, "EF_FUEL"] = df["EF_FUEL_raw"] * WLTP_CORR
stock = df.groupby(["region", "year"], as_index=False)[["BEV", "PHEV"]].sum()
icev = icev_only_factors(df[["region", "year", "EF_FUEL"]].drop_duplicates(), stock)
df = df.merge(icev, on=["region", "year"], how="left", validate="many_to_one")
if df["EF_ICEV"].isna().any():
    raise ValueError("Missing EF_ICEV")

uf = df["year"].map(utility_factor)
use_g_km = {
    "ICEV": df["EF_ICEV"],
    "BEV": ETA_ELE * df["CI_consumed"],
    "PHEV": uf * ETA_ELE * df["CI_consumed"] + (1 - uf) * df["EF_ICEV"],
    "FCEV": pd.Series(H_CONS * CI_H2, index=df.index),
}
cycle_g_km = {kind: BASE.cycle_g_km(kind) for kind in KINDS}
for kind, value in cycle_g_km.items():
    print(f"  {kind}: embodied {BASE.embodied_t(kind):.2f} t, cycle {value:.1f} g/km")

df["N_EV"] = df["BEV"] + df["PHEV"] + df["FCEV"]
for kind in KINDS:
    df[f"E_{kind}_use_t"] = df[kind] * L * use_g_km[kind] / 1e6
    df[f"E_{kind}_t"] = df[f"E_{kind}_use_t"] + df[kind] * L * cycle_g_km[kind] / 1e6

df["E_EV_hyp_use_t"] = df["N_EV"] * L * use_g_km["ICEV"] / 1e6
df["E_EV_hyp_t"] = df["E_EV_hyp_use_t"] + df["N_EV"] * L * cycle_g_km["ICEV"] / 1e6
df["E_EV_act_t"] = df["E_BEV_t"] + df["E_PHEV_t"] + df["E_FCEV_t"]
df["E_EV_saved_t"] = df["E_EV_hyp_t"] - df["E_EV_act_t"]
df["E_EV_saved_use_t"] = df["E_EV_hyp_use_t"] - df["E_BEV_use_t"] - df["E_PHEV_use_t"] - df["E_FCEV_use_t"]

has_ev = df["N_EV"] > 0
df["saved_per_EV"] = np.where(has_ev, df["E_EV_saved_t"] / df["N_EV"], np.nan)
df["saved_use_per_EV"] = np.where(has_ev, df["E_EV_saved_use_t"] / df["N_EV"], np.nan)
df["bev_share_ev"] = np.where(has_ev, df["BEV"] / df["N_EV"], np.nan)

keep = [
    "region", "cntr_code", "city", "city_name", "UID", "year",
    "BEV", "PHEV", "FCEV", "ICEV", "N_EV",
    "CI_electric", "CI_consumed", "EF_FUEL", "EF_FUEL_raw", "EF_ICEV",
    "E_ICEV_t", "E_BEV_t", "E_PHEV_t", "E_FCEV_t",
    "E_EV_saved_t", "E_EV_saved_use_t", "E_EV_hyp_t", "E_EV_act_t",
    "saved_per_EV", "saved_use_per_EV", "bev_share_ev", "ev_share",
    "gdp_per_cap", "pop", "log_pop", "light_per_cap", "light_mean_per_cap",
]
df[keep].sort_values(["region", "city", "year"]).to_csv(OUT_CSV, index=False, float_format="%.6f")
print(f"Saved {OUT_CSV}")

nat = df.groupby(["region", "year"]).agg(
    BEV=("BEV", "sum"), PHEV=("PHEV", "sum"), FCEV=("FCEV", "sum"), ICEV=("ICEV", "sum"),
    N_EV=("N_EV", "sum"), E_EV_saved_t=("E_EV_saved_t", "sum"), E_EV_saved_use_t=("E_EV_saved_use_t", "sum"),
    CI_electric=("CI_electric", "first"), CI_consumed=("CI_consumed", "first"),
    EF_FUEL=("EF_FUEL", "first"), EF_ICEV=("EF_ICEV", "first"),
).reset_index()
nat["saved_per_EV"] = np.where(nat["N_EV"] > 0, nat["E_EV_saved_t"] / nat["N_EV"], np.nan)
nat["saved_use_per_EV"] = np.where(nat["N_EV"] > 0, nat["E_EV_saved_use_t"] / nat["N_EV"], np.nan)
nat["bev_share_ev"] = np.where(nat["N_EV"] > 0, nat["BEV"] / nat["N_EV"], np.nan)
fleet = nat[KINDS].sum(axis=1)
nat["ev_share"] = np.where(fleet > 0, nat["N_EV"] / fleet, np.nan)
nat.to_csv(NAT_CSV, index=False, float_format="%.6f")
print(f"Saved {NAT_CSV}")

eu = nat.groupby("year")[["N_EV", "E_EV_saved_t", "E_EV_saved_use_t"]].sum()
eu["per_EV"] = eu["E_EV_saved_t"] / eu["N_EV"]
print(eu.round(3).to_string())
