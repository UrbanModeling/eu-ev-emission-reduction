"""Urban-rural comparison by functional urban area: city cores, commuting zones, outside FUAs.
Outputs: paper/tables/fua_*.csv"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEG = ROOT / "data/external/degurba"
EXT = ROOT / "data/external"
TAB = ROOT / "paper/tables"
C11 = ["SE", "NO", "DK", "FI", "NL", "CH", "DE", "UK", "FR", "IT", "ES"]
PRIV5 = ["DK", "NL", "CH", "UK", "FR"]
CLASSES = ["core", "commuting", "outside"]
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def read_list(fname, countries):
    """City and FUA membership by GISCO id; sheets missing from a list are skipped."""
    have = pd.ExcelFile(DEG / fname).sheet_names
    out = []
    for c in [c for c in countries if c in have]:
        x = pd.read_excel(DEG / fname, sheet_name=c, dtype=str)
        x.columns = [str(k).strip().upper().replace(" ", "_") for k in x.columns]
        if "LAU_CODE" not in x.columns or x["LAU_CODE"].isna().all():
            continue
        x = x[x["LAU_CODE"].notna()]
        gid = x["EU_LAU_CODE"].str.strip() if "EU_LAU_CODE" in x.columns else c + "_" + x["LAU_CODE"].str.strip()
        city = x["CITY_ID"] if "CITY_ID" in x.columns else pd.Series(np.nan, index=x.index)
        fua = x["FUA_ID"] if "FUA_ID" in x.columns else pd.Series(np.nan, index=x.index)
        fua_name = x["FUA_NAME"] if "FUA_NAME" in x.columns else pd.Series(np.nan, index=x.index)
        out.append(pd.DataFrame({"gisco_id": gid.values, "city_id": city.str.strip().values,
                                 "fua_id": fua.str.strip().values, "fua_name": fua_name.values}))
    return pd.concat(out) if out else pd.DataFrame(columns=["gisco_id", "city_id", "fua_id", "fua_name"])


lists = [read_list(f, [c for c in C11 if c != "UK"]) for f in
         ["EU-27-LAU-2023-NUTS-2021.xlsx", "EU-27-LAU-2022-NUTS-2021.xlsx", "EU-27-LAU-2021-NUTS-2021.xlsx"]]
lists.append(read_list("EU-28-LAU-2019-NUTS-2016.xlsx", ["UK"]))
fl = pd.concat(lists).drop_duplicates("gisco_id", keep="first")
fl["cls"] = np.where(fl["city_id"].notna(), "core", np.where(fl["fua_id"].notna(), "commuting", "outside"))

lau = pd.read_csv(ROOT / "data/source/result_city.csv", usecols=["gisco_id", "cntr_code", "year", "pop"])
lau = lau[(lau["year"] == 2023) & lau["cntr_code"].isin(C11)].drop(columns="year")
lau = lau.merge(fl, on="gisco_id", how="left")
cov = lau.groupby("cntr_code").apply(lambda g: pd.Series({
    "n_lau": len(g), "matched": g["cls"].notna().sum(),
    "pop_matched_pct": g.loc[g["cls"].notna(), "pop"].sum() / g["pop"].sum() * 100,
    "pop_core_pct": g.loc[g["cls"] == "core", "pop"].sum() / g["pop"].sum() * 100,
    "pop_commuting_pct": g.loc[g["cls"] == "commuting", "pop"].sum() / g["pop"].sum() * 100,
    "pop_outside_pct": g.loc[g["cls"] == "outside", "pop"].sum() / g["pop"].sum() * 100,
    "n_fua": g["fua_id"].nunique()}), include_groups=False).reindex(C11)
cov.to_csv(TAB / "fua_coverage.csv", float_format="%.2f")

# FUA size from LAU population
fua_pop = lau.dropna(subset=["fua_id"]).groupby("fua_id")["pop"].sum()
lau["fua_pop"] = lau["fua_id"].map(fua_pop)

# LAU -> analysis unit: class and FUA with the largest population share
cw = pd.read_csv(EXT / "lau_crosswalk.csv")[["gisco_id", "unit"]]
lau = lau.merge(cw, on="gisco_id", how="left")
lau["unit"] = lau["unit"].fillna(lau["gisco_id"])
m = lau.dropna(subset=["cls"])
shares = m.pivot_table(index=["cntr_code", "unit"], columns="cls", values="pop", aggfunc="sum").fillna(0)
shares = shares[shares.sum(axis=1) > 0]
shares = shares.div(shares.sum(axis=1), axis=0).reindex(columns=CLASSES, fill_value=0)
unit_cls = shares.idxmax(axis=1).rename("fua_class")
fu = m.dropna(subset=["fua_id"]).groupby(["cntr_code", "unit", "fua_id"])["pop"].sum().reset_index()
fu = fu.sort_values("pop").drop_duplicates(["cntr_code", "unit"], keep="last").set_index(["cntr_code", "unit"])
units = pd.concat([unit_cls, shares.add_prefix("pop_share_")], axis=1)
units["fua_id"] = fu["fua_id"]
units["fua_pop"] = units["fua_id"].map(fua_pop)
units.loc[units["fua_class"] == "outside", ["fua_id", "fua_pop"]] = np.nan
units = units.reset_index()
units.to_csv(EXT / "unit_fua.csv", index=False, float_format="%.4f")


def size_band(p):
    if pd.isna(p):
        return "outside FUA"
    return ">= 1 million" if p >= 1e6 else ("250,000-1 million" if p >= 2.5e5 else "< 250,000")


def by_class(u, col, levels):
    tot = u.groupby("cntr_code")[["EV", "cars", "pop", "sav_t"]].sum()
    s = u.groupby(["cntr_code", col])[["EV", "cars", "pop", "sav_t"]].sum().reset_index()
    s = s.merge(tot.add_suffix("_nat"), left_on="cntr_code", right_index=True)
    s["n_units"] = u.groupby(["cntr_code", col]).size().values
    s["pop_share"] = s["pop"] / s["pop_nat"] * 100
    s["EV_share_of_cars"] = s["EV"] / s["cars"] * 100
    s["cars_per_cap"] = s["cars"] / s["pop"]
    s["kg_per_cap"] = s["sav_t"] / s["pop"] * 1e3
    s["kgcap_rel_national"] = s["kg_per_cap"] / (s["sav_t_nat"] / s["pop_nat"] * 1e3)
    s[col] = pd.Categorical(s[col], levels)
    return s.sort_values(["cntr_code", col])[["cntr_code", col, "n_units", "pop_share", "EV_share_of_cars", "cars_per_cap",
                                             "kg_per_cap", "kgcap_rel_national"]]


rows, summ, size_rows = [], [], []
for scope, fn in [("all", "observed_units_2023.csv"), ("private", "observed_units_2023_private.csv")]:
    u = pd.read_csv(ROOT / "data" / fn).merge(units, on=["cntr_code", "unit"], how="inner")
    u = u[u["cntr_code"].isin(C11)]
    k = by_class(u, "fua_class", CLASSES).assign(scope=scope)
    rows.append(k)
    # FUA as a whole (core + commuting) vs outside
    u2 = u.assign(fua_whole=np.where(u["fua_class"] == "outside", "outside", "FUA"))
    w2 = by_class(u2, "fua_whole", ["FUA", "outside"]).set_index(["cntr_code", "fua_whole"])
    w = k.set_index(["cntr_code", "fua_class"])
    for c in C11:
        g = lambda cl, v: w.at[(c, cl), v] if (c, cl) in w.index else np.nan
        h = lambda cl, v: w2.at[(c, cl), v] if (c, cl) in w2.index else np.nan
        summ.append({"scope": scope, "country": c,
                     "EVshare_core_outside": g("core", "EV_share_of_cars") / g("outside", "EV_share_of_cars"),
                     "EVshare_commuting_outside": g("commuting", "EV_share_of_cars") / g("outside", "EV_share_of_cars"),
                     "EVshare_FUA_outside": h("FUA", "EV_share_of_cars") / h("outside", "EV_share_of_cars"),
                     "kgcap_core_outside": g("core", "kg_per_cap") / g("outside", "kg_per_cap"),
                     "kgcap_commuting_outside": g("commuting", "kg_per_cap") / g("outside", "kg_per_cap"),
                     "kgcap_FUA_outside": h("FUA", "kg_per_cap") / h("outside", "kg_per_cap"),
                     "carcap_core_outside": g("core", "cars_per_cap") / g("outside", "cars_per_cap"),
                     "pop_core": g("core", "pop_share"), "pop_commuting": g("commuting", "pop_share"), "pop_outside": g("outside", "pop_share")})
    # by FUA size: cores and commuting zones of large, medium and small FUAs
    u3 = u.assign(band=[size_band(p) for p in u["fua_pop"]])
    u3["band_cls"] = np.where(u3["band"] == "outside FUA", "outside FUA", u3["band"] + ", " + u3["fua_class"])
    lev = [f"{b}, {c}" for b in [">= 1 million", "250,000-1 million", "< 250,000"] for c in ["core", "commuting"]] + ["outside FUA"]
    size_rows.append(by_class(u3, "band_cls", lev).assign(scope=scope))

classes = pd.concat(rows)
classes.to_csv(TAB / "fua_classes.csv", index=False, float_format="%.4f")
summary = pd.DataFrame(summ)
summary.to_csv(TAB / "fua_summary.csv", index=False, float_format="%.4f")
size = pd.concat(size_rows)
size.to_csv(TAB / "fua_size.csv", index=False, float_format="%.4f")

print("== coverage\n", cov.round(1).to_string())
print("== units by class\n", units.groupby(["cntr_code", "fua_class"]).size().unstack().reindex(C11).to_string())
print("== ratios to areas outside FUAs\n", summary.set_index(["scope", "country"]).round(2).to_string())
print("== per-resident savings relative to national by FUA size, private keepers (5 countries)\n",
      size[(size["scope"] == "private") & size["cntr_code"].isin(PRIV5)].pivot(index="band_cls", columns="cntr_code", values="kgcap_rel_national")
      .round(2).to_string())
