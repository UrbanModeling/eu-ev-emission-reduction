"""Urban-rural comparison by Eurostat degree of urbanisation (DEGURBA). Outputs: paper/tables/degurba_*.csv"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data/external"
DEG = EXT / "degurba"
TAB = ROOT / "paper/tables"
C11 = ["SE", "NO", "DK", "FI", "NL", "CH", "DE", "UK", "FR", "IT", "ES"]
LABEL = {1: "city", 2: "town/suburb", 3: "rural"}
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

# ------------------------------------------------------------------ DEGURBA per LAU
def read_list(fname, countries):
    """DEGURBA by GISCO id; sheets missing from a list are skipped. Older lists have only the national LAU code."""
    have = pd.ExcelFile(DEG / fname).sheet_names
    out = []
    for c in [c for c in countries if c in have]:
        x = pd.read_excel(DEG / fname, sheet_name=c, dtype=str)
        x.columns = [str(k).strip().upper() for k in x.columns]
        x = x[x["DEGURBA"].notna()]
        gid = x["EU LAU CODE"].str.strip() if "EU LAU CODE" in x.columns else c + "_" + x["LAU CODE"].str.strip()
        out.append(pd.DataFrame({"gisco_id": gid, "degurba": pd.to_numeric(x["DEGURBA"], errors="coerce")}))
    return pd.concat(out) if out else pd.DataFrame(columns=["gisco_id", "degurba"])


lists = [read_list(f, C11) for f in ["EU-27-LAU-2023-NUTS-2021.xlsx", "EU-27-LAU-2022-NUTS-2021.xlsx",
                                     "EU-27-LAU-2021-NUTS-2021.xlsx", "EU-28-LAU-2019-NUTS-2016.xlsx"]]
# earlier lists only fill codes missing from later ones
deg = pd.concat(lists).dropna().drop_duplicates("gisco_id", keep="first")

lau = pd.read_csv(ROOT / "data/source/result_city.csv", usecols=["gisco_id", "cntr_code", "year", "pop"])
lau = lau[(lau["year"] == 2023) & lau["cntr_code"].isin(C11)].drop(columns="year")
lau = lau.merge(deg, on="gisco_id", how="left")
cov = lau.groupby("cntr_code").apply(lambda g: pd.Series({
    "n_lau": len(g), "matched": g["degurba"].notna().sum(),
    "pop_matched_pct": g.loc[g["degurba"].notna(), "pop"].sum() / g["pop"].sum() * 100}), include_groups=False)
cov.to_csv(TAB / "degurba_coverage.csv", float_format="%.2f")

# LAU -> analysis unit
cw = pd.read_csv(EXT / "lau_crosswalk.csv")[["gisco_id", "unit"]]
lau = lau.merge(cw, on="gisco_id", how="left")
lau["unit"] = lau["unit"].fillna(lau["gisco_id"])
shares = lau.dropna(subset=["degurba"]).pivot_table(index=["cntr_code", "unit"], columns="degurba", values="pop", aggfunc="sum").fillna(0)
shares = shares.div(shares.sum(axis=1), axis=0)
shares.columns = [f"pop_share_{LABEL[int(c)]}" for c in shares.columns]
unit_deg = shares.copy()
unit_deg["degurba"] = shares.values.argmax(axis=1) + 1
unit_deg["n_lau"] = lau.groupby(["cntr_code", "unit"]).size()
unit_deg = unit_deg.reset_index()
unit_deg.to_csv(EXT / "unit_degurba.csv", index=False, float_format="%.4f")


# ------------------------------------------------------------------ cross-section 2023 by DEGURBA class
def by_class(units):
    u = units.merge(unit_deg[["cntr_code", "unit", "degurba"]], on=["cntr_code", "unit"], how="left")
    rows = []
    for c in C11:
        g = u[(u["cntr_code"] == c) & u["degurba"].notna()]
        tot = g[["pop", "EV", "cars", "sav_t"]].sum()
        for k in [1, 2, 3]:
            h = g[g["degurba"] == k]
            if h.empty:
                continue
            s = h[["pop", "EV", "cars", "sav_t"]].sum()
            rows.append({"country": c, "class": LABEL[k], "n_units": len(h),
                         "pop_share": s["pop"] / tot["pop"] * 100, "EV_share_of_country_EV": s["EV"] / tot["EV"] * 100,
                         "EV_share_of_cars": s["EV"] / s["cars"] * 100, "cars_per_cap": s["cars"] / s["pop"],
                         "kg_per_cap": s["sav_t"] / s["pop"] * 1e3})
    r = pd.DataFrame(rows)
    w = r.pivot(index="country", columns="class", values=["EV_share_of_cars", "kg_per_cap", "cars_per_cap", "pop_share", "EV_share_of_country_EV"])
    summ = pd.DataFrame({
        "units_city": r[r["class"] == "city"].set_index("country")["n_units"],
        "units_rural": r[r["class"] == "rural"].set_index("country")["n_units"],
        "EVshare_city": w[("EV_share_of_cars", "city")], "EVshare_town": w[("EV_share_of_cars", "town/suburb")],
        "EVshare_rural": w[("EV_share_of_cars", "rural")],
        "EVshare_ratio_city_rural": w[("EV_share_of_cars", "city")] / w[("EV_share_of_cars", "rural")],
        "kgcap_city": w[("kg_per_cap", "city")], "kgcap_town": w[("kg_per_cap", "town/suburb")], "kgcap_rural": w[("kg_per_cap", "rural")],
        "kgcap_ratio_city_rural": w[("kg_per_cap", "city")] / w[("kg_per_cap", "rural")],
        "carcap_city": w[("cars_per_cap", "city")], "carcap_rural": w[("cars_per_cap", "rural")],
        "pop_share_city": w[("pop_share", "city")], "EV_share_city": w[("EV_share_of_country_EV", "city")],
        "pop_share_rural": w[("pop_share", "rural")], "EV_share_rural": w[("EV_share_of_country_EV", "rural")],
    }).reindex(C11)
    return r, summ


res = {}
for sfx in ["", "_private"]:
    units = pd.read_csv(ROOT / f"data/observed_units_2023{sfx}.csv")
    long, summ = by_class(units)
    long.to_csv(TAB / f"degurba_classes{sfx}.csv", index=False, float_format="%.3f")
    summ.to_csv(TAB / f"degurba_summary{sfx}.csv", float_format="%.3f")
    res[sfx] = summ

# ------------------------------------------------------------------ city/rural ratio over time
o4 = pd.read_csv(EXT / "obs_fleet_4c.csv").rename(columns={"city": "unit"})
nn = pd.read_csv(ROOT / "data/nordic_lau_observed.csv").rename(columns={"city": "unit", "cars_obs": "cars"})
nn["EV"] = nn["BEV_obs"] + nn["PHEV_obs"].fillna(0)
nn = nn[(nn["cntr_code"] == "SE") | (nn["year"] >= 2020)]
ts_rows = []
for scope in ["all", "private"]:
    a = o4[o4["cntr_code"].isin(["DK", "FR", "UK", "CH"])].copy()
    if scope == "private":
        a["EV"], a["cars"] = a["EV_priv"], a["cars_priv"]
    t = pd.concat([a[["cntr_code", "unit", "year", "EV", "cars"]], nn[["cntr_code", "unit", "year", "EV", "cars"]]])
    t = t.merge(unit_deg[["cntr_code", "unit", "degurba"]], on=["cntr_code", "unit"], how="inner")
    g = t.groupby(["cntr_code", "year", "degurba"])[["EV", "cars"]].sum()
    g["share"] = g["EV"] / g["cars"] * 100
    g = g["share"].unstack("degurba")
    g = g[(g.index.get_level_values("year") >= 2015) & (g[1] > 0.2)]
    for (c, y), r in g.iterrows():
        ts_rows.append({"scope": scope, "country": c, "year": y, "city": r[1], "town": r.get(2), "rural": r[3], "ratio_city_rural": r[1] / r[3]})
ts = pd.DataFrame(ts_rows)
ts.to_csv(TAB / "degurba_ts.csv", index=False, float_format="%.3f")

print("== DEGURBA coverage\n", cov.round(1).to_string())
print("== units by class\n", unit_deg.groupby(["cntr_code", "degurba"]).size().unstack().reindex(C11).to_string())
for sfx, s in res.items():
    print(f"== summary {sfx or 'all'}\n", s.round(2).to_string())
print("== city/rural EV-share ratio over time\n",
      ts.pivot_table(index=["scope", "country"], columns="year", values="ratio_city_rural").round(2).to_string())
