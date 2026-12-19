"""Life cycle refinements at national level, 2011-2023:
real-world ICEV fuel use, real-world PHEV utility factor, battery by model year, and all three combined;
lifetime savings of a new BEV with a static or a dynamic grid. Outputs: paper/tables/lca_*.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from lca_params import BASE, CI_H2, ETA_ELE, H_CONS, L, utility_factor  # noqa: E402

TAB = ROOT / "paper/tables"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

# ---------------------------------------------------------------- literature parameters
# real-world vs WLTP fuel use of ICEVs: EC COM(2024) 122, Table 3; Dornoff et al. 2020
REAL_GAP = {"base": 1.181, "low": 1.14, "high": 1.212}
# PHEV real-world electric driving share, private and company cars: Plötz et al. 2022
UF_PRIVATE, UF_COMPANY = 0.47, 0.13
UF_DEFAULT_PRIVATE_SHARE = 0.5                           # countries without an observed private/company split
UF_REAL = {"base": None, "low": 0.25, "high": 0.40}      # base = country-specific mix (see phev_uf_by_country)
# battery of new cars by model year, kWh, interpolated: IVL C444; Bieker 2021; Hill et al. 2020; IEA GEVO 2026
BATT_KWH = {"BEV": {2011: 24, 2014: 24, 2019: 45, 2020: 52, 2024: 70, 2025: 70},
            "PHEV": {2011: 8, 2016: 8, 2021: 9.7, 2024: 17.5, 2025: 20}}
# battery production intensity, kg CO2e/kWh: IVL C243 and C444 midpoints; Bieker 2021, -20% by 2030
BATT_KG = {2011: 175, 2015: 175, 2019: 84, 2021: 60, 2030: 48}
# lifetime 225,000 km (Hill et al. 2020) at 12,500 km/yr
LIFE_YEARS = round(BASE.lifetime_km / L)                # 18
GRID_FLOOR = 15.0                                       # gCO2e/kWh, wind/hydro/nuclear life-cycle level


def interp(table, year):
    ys = sorted(table)
    return float(np.interp(year, ys, [table[y] for y in ys]))


nat = pd.read_csv(ROOT / "data/national_emissions.csv")
nat["CI_cons"] = nat["CI_consumed"]
td = nat["CI_consumed"] / nat["CI_electric"]            # 1 / (1 - loss)


def cycle_g_km(kind, battery_t=None):
    if battery_t is None:
        return BASE.cycle_g_km(kind)
    emb = BASE.glider_t[kind] + battery_t
    return emb * 1e6 / BASE.lifetime_km + BASE.maint_g_km[kind]


# ---------------------------------------------------------------- vintage battery of the stock
def stock_battery_t(df):
    """Registration-weighted battery burden (t/vehicle) of the stock in each country-year."""
    out = []
    for r, g in df.sort_values("year").groupby("region"):
        g = g.set_index("year")
        rows = {}
        for kind in ["BEV", "PHEV"]:
            add = g[kind].diff().fillna(g[kind]).clip(lower=0)
            new_t = pd.Series({y: interp(BATT_KWH[kind], y) * interp(BATT_KG, y) / 1000 for y in g.index})
            cum_w = (add * new_t).cumsum()
            cum_n = add.cumsum()
            rows[kind] = (cum_w / cum_n.replace(0, np.nan)).fillna(new_t)
        out.append(pd.DataFrame({"region": r, "year": g.index, "batt_t_BEV": rows["BEV"].values, "batt_t_PHEV": rows["PHEV"].values}))
    return pd.concat(out)


nat = nat.merge(stock_battery_t(nat), on=["region", "year"])


def phev_uf_by_country():
    """UF = UF_PRIVATE x private share + UF_COMPANY x company share of the 2023 PHEV stock (observed fleets)."""
    names = {"DK": "Denmark", "FR": "France", "UK": "United Kingdom", "CH": "Switzerland", "NL": "Netherlands"}
    ob = pd.read_csv(ROOT / "data/external/obs_fleet_4c.csv")
    ob = ob[(ob["year"] == 2023) & ob["cntr_code"].isin(names)]
    g = ob.groupby("cntr_code")[["PHEV", "PHEV_priv"]].sum()
    share = (g["PHEV_priv"] / g["PHEV"]).rename(index=names)
    share.loc["Netherlands"] = np.nan  # NL table already excludes unlinked company cars; use default
    out = pd.Series(UF_DEFAULT_PRIVATE_SHARE, index=nat["region"].unique())
    out.update(share.dropna())
    return pd.DataFrame({"private_share": out, "UF": UF_PRIVATE * out + UF_COMPANY * (1 - out)})


uf_tab = phev_uf_by_country()
uf_tab.to_csv(TAB / "lca_phev_uf_by_country.csv", float_format="%.3f")
nat["uf_country"] = nat["region"].map(uf_tab["UF"])


def annual(df, gap=1.0, uf=None, vintage=False):
    ef = df["EF_ICEV"] * gap
    u = df["year"].map(utility_factor) if uf is None else uf
    cyc_i = cycle_g_km("ICEV")
    cyc_b = cycle_g_km("BEV", df["batt_t_BEV"]) if vintage else cycle_g_km("BEV")
    cyc_p = cycle_g_km("PHEV", df["batt_t_PHEV"]) if vintage else cycle_g_km("PHEV")
    cyc_f = cycle_g_km("FCEV")
    ice = ef + cyc_i
    bev = ETA_ELE * df["CI_cons"] + cyc_b
    phev = u * ETA_ELE * df["CI_cons"] + (1 - u) * ef + cyc_p
    fcev = H_CONS * CI_H2 + cyc_f
    return (df["BEV"] * (ice - bev) + df["PHEV"] * (ice - phev) + df["FCEV"] * (ice - fcev)) * L / 1e12  # Mt


variants = {
    "base": dict(),
    "V2 ICEV real-world +18.1%": dict(gap=REAL_GAP["base"]),
    "V3 PHEV UF by private/company mix": dict(uf=nat["uf_country"]),
    "V4 battery by model year": dict(vintage=True),
    "all (V2+V3+V4)": dict(gap=REAL_GAP["base"], uf=nat["uf_country"], vintage=True),
    "all, low (gap 14%, UF 25%)": dict(gap=REAL_GAP["low"], uf=UF_REAL["low"], vintage=True),
    "all, high (gap 21.2%, UF 40%)": dict(gap=REAL_GAP["high"], uf=UF_REAL["high"], vintage=True),
}
for name, kw in variants.items():
    nat[name] = annual(nat, **kw)
chk = (nat["base"] - nat["E_EV_saved_t"] / 1e6).abs().max()
print(f"base reproduces calc_emissions savings: max abs diff {chk:.6f} Mt")

eu = nat.groupby("year")[list(variants)].sum()
summary = pd.DataFrame({"2023_Mt": eu.loc[2023], "2011-2023_Mt": eu.sum()})
summary["2023_vs_base_%"] = (summary["2023_Mt"] / summary.loc["base", "2023_Mt"] - 1) * 100
summary["cum_vs_base_%"] = (summary["2011-2023_Mt"] / summary.loc["base", "2011-2023_Mt"] - 1) * 100
summary.to_csv(TAB / "lca_annual_variants.csv", float_format="%.3f")
c23 = nat[nat["year"] == 2023].set_index("region")[list(variants)]
c23.to_csv(TAB / "lca_country_2023.csv", float_format="%.4f")
nat[["region", "year", "batt_t_BEV", "batt_t_PHEV"]].to_csv(TAB / "lca_stock_battery_t.csv", index=False, float_format="%.3f")

# ---------------------------------------------------------------- lifetime savings per new BEV, static vs dynamic grid
traj = []
for r, g in nat.groupby("region"):
    g = g.sort_values("year")
    slope = np.polyfit(g["year"], np.log(g["CI_electric"]), 1)[0]
    rate = float(np.clip(-slope, 0.0, 0.08))
    traj.append({"region": r, "annual_decline_%": rate * 100})
traj = pd.DataFrame(traj).set_index("region")
life = []
for _, row in nat[nat["year"].isin([2015, 2020, 2023])].iterrows():
    r, y = row["region"], int(row["year"])
    rate = traj.at[r, "annual_decline_%"] / 100
    path = np.maximum(row["CI_electric"] * (1 - rate) ** np.arange(LIFE_YEARS), GRID_FLOOR)
    ci_dyn = path.mean() * td.loc[_]
    path15 = np.maximum(row["CI_electric"] * (1 - rate) ** np.arange(15), GRID_FLOOR)
    ci_dyn15 = path15.mean() * td.loc[_]
    ef = row["EF_ICEV"] * REAL_GAP["base"]
    batt = interp(BATT_KWH["BEV"], y) * interp(BATT_KG, y) / 1000
    ice = ef + cycle_g_km("ICEV")
    for label, ci in [("static", row["CI_cons"]), ("dynamic", ci_dyn), ("dynamic15y", ci_dyn15)]:
        bev = ETA_ELE * ci + cycle_g_km("BEV", batt)
        life.append({"region": r, "purchase_year": y, "grid": label, "CI_lifetime": ci,
                     "lifetime_saving_t": (ice - bev) * BASE.lifetime_km / 1e6,
                     "saving_pct": (ice - bev) / ice * 100})
life = pd.DataFrame(life)
lw = life.pivot_table(index=["region", "purchase_year"], columns="grid", values=["CI_lifetime", "lifetime_saving_t", "saving_pct"])
lw.columns = [f"{a}_{b}" for a, b in lw.columns]
lw = lw.join(traj, on="region")
lw.to_csv(TAB / "lca_lifetime_per_bev.csv", float_format="%.2f")

print("== EU14 annual net savings by variant\n", summary.round(2).to_string())
print("== stock battery burden, t/vehicle (EU14 median)\n", nat.groupby("year")[["batt_t_BEV", "batt_t_PHEV"]].median().round(2).to_string())
print("== 2023 by country (Mt)\n", c23.round(3).to_string())
print("== lifetime savings per new BEV (t), real-world ICEV, battery of purchase year\n",
      lw.xs(2023, level="purchase_year")[["CI_lifetime_static", "CI_lifetime_dynamic", "lifetime_saving_t_static", "lifetime_saving_t_dynamic", "lifetime_saving_t_dynamic15y",
                                          "saving_pct_static", "saving_pct_dynamic", "annual_decline_%"]].round(1).to_string())
