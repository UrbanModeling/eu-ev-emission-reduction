"""Observed municipal fleets for DK, FI, NL, CH, DE, UK, FR, IT, ES and the LAU to analysis unit crosswalk.
Outputs: data/external/obs_fleet_4c.csv, data/external/lau_crosswalk.csv"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data/external"
out = []

# Denmark: BIL710, 1 January stock -> end of previous year
dk = pd.read_csv(EXT / "dk/bil710_codes.csv", sep=";", dtype=str)
dk["code"] = dk["OMRÅDE"].str.split(" ").str[0]
dk["driv"] = dk["DRIV"].str.split(" ").str[0]
dk["year"] = dk["TID"].str[:4].astype(int) - 1
dk["n"] = pd.to_numeric(dk["INDHOLD"], errors="coerce")
dk["own"] = dk["EJER"].str.split(" ").str[0]
dk = dk[(dk["code"].str.len() == 3) & ~dk["code"].str.match(r"^(000|08\d)$")]
dk = dk.pivot_table(index=["code", "year"], columns=["own", "driv"], values="n", aggfunc="sum")
dk = pd.DataFrame({"cars": dk[("1000", "20200")], "BEV": dk[("1000", "20225")], "PHEV": dk[("1000", "20232")],
                   "cars_priv": dk[("1100", "20200")], "BEV_priv": dk[("1100", "20225")], "PHEV_priv": dk[("1100", "20232")]}).reset_index()
dk["city"] = "DK_" + dk["code"]
dk["cntr_code"] = "DK"
dk["source_date"] = (dk["year"] + 1).astype(str) + "-01-01"
PRIV = ["BEV_priv", "PHEV_priv", "cars_priv"]
out.append(dk[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])

# Finland: latest municipal snapshot
fi = pd.read_csv(EXT / "fi/traficom_101_municipality_fuel_latest.csv", dtype=str)
fi = fi[fi["Alue"].str.startswith("KU")]
fi["n"] = pd.to_numeric(fi["value"], errors="coerce")
fi = fi.pivot_table(index="Alue", columns="Käyttövoima", values="n", aggfunc="sum").reset_index()
fi["city"] = "FI_" + fi["Alue"].str[2:]
fi["cars"] = fi["YH"]
fi["BEV"] = fi["04"]
fi["PHEV"] = fi[["39", "44"]].sum(axis=1, min_count=1)
snap = pd.read_csv(EXT / "fi/traficom_101_municipality_fuel_latest.csv", nrows=1)["snapshot"].iloc[0]
fi["source_date"] = str(snap)[:10]
fi["year"] = int(str(snap)[:4]) if str(snap)[:4].isdigit() else 2026
fi["cntr_code"] = "FI"
out.append(fi[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"]])

# France: SDES in-use passenger cars at 1 January by commune x fuel (Electrique = BEV, "HR" = plug-in hybrid).
# Agence ORE counts every car still registered (~70 M), so it is not used as the denominator.
fr = pd.read_csv(EXT / "fr/sdes_parc_communal_vp.csv", sep=";", dtype={"COMMUNE_CODE": str})
fr = fr[fr["GROUPE"] == "VP"]
code = fr["COMMUNE_CODE"].str.zfill(5)
code = code.mask(code.str.match(r"^751\d\d$"), "75056").mask(code.str.match(r"^6938\d$"), "69123").mask(code.str.match(r"^132\d\d$"), "13055")
fr["code"] = code
fr["kind"] = np.select([fr["CARBURANT"].eq("Electrique"), fr["CARBURANT"].str.endswith(" HR")], ["BEV", "PHEV"], "other")
pcols = [c for c in fr.columns if c.startswith("PARC_")]
fr["priv"] = fr["STATUT_UTILISATEUR"].eq("Particulier")
parts = []
for scope, sub in [("", fr), ("_priv", fr[fr["priv"]])]:
    s = sub.groupby(["code", "kind"])[pcols].sum().stack().rename("n").reset_index()
    s["year"] = s["level_2"].str[5:].astype(int) - 1
    s = s.pivot_table(index=["code", "year"], columns="kind", values="n", aggfunc="sum")
    s["cars"] = s[["BEV", "PHEV", "other"]].sum(axis=1)
    parts.append(s[["BEV", "PHEV", "cars"]].add_suffix(scope))
fr = pd.concat(parts, axis=1).reset_index()
fr = fr[~fr["code"].str.endswith("000")]  # unknown commune within department
fr["city"] = "FR_" + fr["code"]
fr["cntr_code"] = "FR"
fr["source_date"] = (fr["year"] + 1).astype(str) + "-01-01"
out.append(fr[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])

# UK: VEH0142 plug-ins (cars) and VEH0105 all licensed cars (thousands); total and private keepership
pv_all = pd.read_csv(EXT / "uk/veh0142_raw.csv", header=4, low_memory=False)
pv_all = pv_all[(pv_all["BodyType"] == "Cars") & pv_all["ONS Code"].str.match(r"^([ENW]0[6789]|S12)")]
ac_all = pd.read_csv(EXT / "uk/veh0105_raw.csv", header=4, low_memory=False)
ac_all = ac_all[(ac_all["BodyType"] == "Cars") & (ac_all["Fuel"] == "Total") & ac_all["ONS Code"].str.match(r"^([ENW]0[6789]|S12)")]
pv = pv_all[pv_all["Keepership"] == "Total"]
qcols = [c for c in pv_all.columns if c.endswith("Q4")]
rows = []
for q in qcols:
    r = {}
    for scope, keep in [("", "Total"), ("_priv", "Private")]:
        p = pv_all[pv_all["Keepership"] == keep][["ONS Code", "Fuel", q]].copy()
        p[q] = pd.to_numeric(p[q], errors="coerce")
        p = p.pivot_table(index="ONS Code", columns="Fuel", values=q, aggfunc="sum")
        r["BEV" + scope] = p.get("Battery electric")
        r["PHEV" + scope] = p[[c for c in p.columns if c.startswith("Plug-in hybrid") or c.startswith("Range extended")]].sum(axis=1, min_count=1)
        if q in ac_all.columns:
            a = ac_all[ac_all["Keepership"] == keep].set_index("ONS Code")[q]
            r["cars" + scope] = pd.to_numeric(a, errors="coerce").groupby(level=0).first() * 1e3
    r = pd.DataFrame(r)
    r["year"] = int(q[:4])
    rows.append(r.reset_index().rename(columns={"ONS Code": "code", "index": "code"}))
uk = pd.concat(rows)
uk["city"] = "UK_" + uk["code"]
uk["cntr_code"] = "UK"
uk["source_date"] = uk["year"].astype(str) + "-12-31"
out.append(uk[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])

# Switzerland: stats.swiss DF_MFZ_0_COMMUNE, passenger cars (100) in stock by commune (2025 boundaries) x owner x fuel
ch = pd.read_csv(EXT / "ch/mfz_commune.csv", usecols=["UV_KT_BEZ_GDE", "UV_RV_OWNER_TYPE", "UV_RV_FUEL", "TIME_PERIOD", "OBS_VALUE"],
                 dtype={"UV_KT_BEZ_GDE": str})
ch = ch[ch["UV_KT_BEZ_GDE"].str.isdigit() & (ch["UV_KT_BEZ_GDE"] != "8100")]
ch["kind"] = ch["UV_RV_FUEL"].map({"EL": "BEV", "HP": "PHEV", "HD": "PHEV", "_T": "cars"})
ch["scope"] = ch["UV_RV_OWNER_TYPE"].map({"_T": "", "N": "_priv"})
ch["col"] = ch["kind"] + ch["scope"]
ch = ch.pivot_table(index=["UV_KT_BEZ_GDE", "TIME_PERIOD"], columns="col", values="OBS_VALUE", aggfunc="sum").reset_index()
ch = ch.rename(columns={"UV_KT_BEZ_GDE": "code", "TIME_PERIOD": "year"})
ch["city"] = "CH_" + ch["code"]
ch["cntr_code"] = "CH"
ch["source_date"] = ch["year"].astype(str) + "-12-31"
out.append(ch[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])

# Netherlands: CBS "Vertekening personenauto's naar gemeente, 1-1-2024" tables 4.1-4.3 (HTML). Covers natural persons
# plus company cars linked to an end user; ~0.7 M unlinked company cars are only known by province and are excluded.
from io import StringIO
import json
tabs = pd.read_html(StringIO((EXT / "nl/cbs_gemeente_2024_resultaten.html").read_text(encoding="utf-8")), thousands=" ")
def nl_tab(i, name):
    t = tabs[i].copy()
    t.columns = ["name", name, name + "_priv", name + "_linked"]
    t["name"] = t["name"].astype(str).str.strip()
    return t.set_index("name")[[name, name + "_priv"]]
nl = pd.concat([nl_tab(0, "cars"), nl_tab(1, "BEV"), nl_tab(2, "PHEV")], axis=1).reset_index()
fix = {"(L.)": "(LI)", "(NH.)": "(NH)", "(O.)": "(OV)", "(Z.)": "(ZE)", "(ZH.)": "(ZH)"}
for a, b in fix.items():
    nl["name"] = nl["name"].str.replace(a, b, regex=False)
reg = pd.DataFrame(json.loads((EXT / "nl/cbs_86409_regio.json").read_text(encoding="utf-8"))["value"])
reg["Key"] = reg["Key"].str.strip()
gm = dict(zip(reg["Title"].str.strip(), reg["Key"]))
nl["code"] = nl["name"].map(gm)
if nl["code"].isna().any():
    print("NL names without code:", nl.loc[nl["code"].isna(), "name"].tolist())
nl = nl.dropna(subset=["code"])
nl["city"] = "NL_" + nl["code"]
nl["year"] = 2023
nl["cntr_code"] = "NL"
nl["source_date"] = "2024-01-01"
out.append(nl[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])
# Dutch mean annual mileage by municipality (all passenger cars), 2025
km = pd.DataFrame(json.loads((EXT / "nl/cbs_86409_mileage.json").read_text(encoding="utf-8"))["value"])
km["Regio"] = km["Regio"].str.strip()
km = km[km["Regio"].str.startswith("GM")][["Regio", "GemiddeldJaarkilometrage_1"]]
km.columns = ["code", "km_all"]
km.assign(city="NL_" + km["code"]).to_csv(EXT / "nl/nl_mileage_gemeente_2025.csv", index=False)

# Italy: ACI Autoritratto 2023, cars by comune x Euro class at 31/12/2023. "Non contemplato" = electric cars
# (nationally it equals the 219,540 BEVs exactly); PHEVs sit inside "ibrido" with HEVs, so Italy is BEV only.
import re
import unicodedata
def _norm(v):
    v = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode().upper().split("/")[0]
    return re.sub(r"[^A-Z]", "", v)
it = pd.read_csv(EXT / "it/av_per_comune_2023_raw.csv", header=1)
it["PROVINCIA"] = it["PROVINCIA"].ffill()
it = it[it["COMUNE"].notna() & ~it["PROVINCIA"].astype(str).str.contains("Totale")]
it["BEV"] = pd.to_numeric(it["Non contemplato"], errors="coerce").fillna(0)
it["cars"] = pd.to_numeric(it["TOTALE"], errors="coerce")
it["k"] = it["COMUNE"].map(_norm)
it = it[~it["k"].duplicated(keep=False)]
lau_it = pd.read_csv(ROOT / "data/source/result_city.csv", usecols=["gisco_id", "muni_name", "cntr_code", "year"])
lau_it = lau_it[(lau_it["year"] == 2023) & (lau_it["cntr_code"] == "IT")].copy()
lau_it["k"] = lau_it["muni_name"].map(_norm)
lau_it = lau_it[~lau_it["k"].duplicated(keep=False)]
it = it.merge(lau_it[["k", "gisco_id"]], on="k", how="inner").rename(columns={"gisco_id": "city"})
it["PHEV"] = np.nan
it["year"] = 2023
it["cntr_code"] = "IT"
it["source_date"] = "2023-12-31"
for c in PRIV:
    it[c] = np.nan
out.append(it[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])

# Spain: DGT "Datos municipales - informacion general", all vehicle types (fuel and badge are not split by vehicle type).
# EV proxy = vehicles with the CERO badge (BEV, PHEV with >40 km range, FCEV, incl. electric motorcycles) / all vehicles.
es_parts = []
for y in [2023, 2024]:
    e = pd.read_excel(EXT / f"es/dgt_municipal_{y}.xlsx", header=0)
    e = e[e["Código INE"].notna()]
    es_parts.append(pd.DataFrame({"city": "ES_" + e["Código INE"].astype(int).astype(str).str.zfill(5),
                                  "BEV": e["Distintivo 0"], "cars": e["Parque Total"], "year": y}))
es = pd.concat(es_parts)
es["PHEV"] = np.nan
es["cntr_code"] = "ES"
es["source_date"] = es["year"].astype(str) + "-12-31"
for c in PRIV:
    es[c] = np.nan
out.append(es[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])

# Germany: KBA FZ1.2, passenger cars at 1 January by registration district (Zulassungsbezirk, ~Kreis) x fuel.
# BEV = "Elektro (BEV)", PHEV = "darunter Plug-in-Hybrid". LAUs (Gemeinden) are aggregated to Kreise.
de = pd.read_excel(EXT / "de/fz1_2024.xlsx", sheet_name="FZ1.2", header=None).iloc[9:, 3:12]
de.columns = ["bez", "cars", "petrol", "diesel", "gas", "hyb", "PHEV", "BEV", "other"]
de = de[de["bez"].astype(str).str.match(r"^\d{5} ")]
de["city"] = "DE_" + de["bez"].str[:5]
for c in ["cars", "BEV", "PHEV"]:
    de[c] = pd.to_numeric(de[c], errors="coerce")
de["year"] = 2023
de["cntr_code"] = "DE"
de["source_date"] = "2024-01-01"
for c in PRIV:
    de[c] = np.nan
out.append(de[["cntr_code", "city", "year", "BEV", "PHEV", "cars", "source_date"] + PRIV])

df = pd.concat(out, ignore_index=True)

# ---------------------------------------------------------------- LAU -> observation-unit crosswalk
# UK: England districts merged into unitary authorities 2019-2023; Scottish LAUs (S30) aggregate to council areas (S12)
MERGED = {
    "E06000060": ["E07000004", "E07000005", "E07000006", "E07000007"],               # Buckinghamshire
    "E06000063": ["E07000026", "E07000028", "E07000029"],                            # Cumberland
    "E06000064": ["E07000027", "E07000030", "E07000031"],                            # Westmorland and Furness
    "E06000061": ["E07000150", "E07000152", "E07000153", "E07000156"],               # North Northamptonshire
    "E06000062": ["E07000151", "E07000154", "E07000155"],                            # West Northamptonshire
    "E06000065": ["E07000163", "E07000164", "E07000165", "E07000166", "E07000167", "E07000168", "E07000169"],  # North Yorkshire
    "E06000066": ["E07000187", "E07000188", "E07000189", "E07000246"],               # Somerset
}
SCOT_GROUP = {  # S30 LAU name -> S12 council name, where they differ
    "Helensburgh and Lomond": "Argyll and Bute", "Argyll and Bute Islands": "Argyll and Bute",
    "Argyll and Bute Mainland": "Argyll and Bute", "North Ayrshire mainland": "North Ayrshire",
    "Arran and Cumbrae": "North Ayrshire", "Ross and Cromarty": "Highland", "Caithness and Sutherland": "Highland",
    "Inverness and Nairn": "Highland", "Badenoch and Strathspey": "Highland", "Lochaber": "Highland",
    "Skye and Lochalsh": "Highland", "West Moray": "Moray", "North East Moray": "Moray",
}
lau_all = pd.read_csv(ROOT / "data/source/result_city.csv", usecols=["gisco_id", "muni_name", "cntr_code", "year"])
lau_all = lau_all[(lau_all["year"] == 2023) & lau_all["cntr_code"].isin(["DK", "FI", "FR", "UK", "CH", "NL", "IT", "ES", "DE"])]
cw = lau_all[["gisco_id", "muni_name", "cntr_code"]].copy()
cw["unit"] = cw["gisco_id"]
old2new = {f"UK_{o}": f"UK_{n}" for n, olds in MERGED.items() for o in olds}
cw["unit"] = cw["gisco_id"].map(old2new).fillna(cw["unit"])
s12 = pv[pv["ONS Code"].str.startswith("S12")][["ONS Code", "ONS Geography"]].drop_duplicates()
s12_by_name = {n.replace("&", "and").strip(): c for c, n in zip(s12["ONS Code"], s12["ONS Geography"])}
is_s30 = cw["gisco_id"].str.startswith("UK_S30")
council = cw.loc[is_s30, "muni_name"].map(lambda n: SCOT_GROUP.get(n, n))
cw.loc[is_s30, "unit"] = "UK_" + council.map(s12_by_name).astype(str)
bad = cw[is_s30 & cw["unit"].eq("UK_nan")]
if len(bad):
    print("Scottish LAUs without a council match:", bad["muni_name"].tolist())
# Netherlands: municipalities merged 2021-2023 -> current code
NL_MERGED = {"GM0003": "GM1979", "GM0010": "GM1979", "GM0024": "GM1979",           # Eemsdelta
             "GM0370": "GM0439",                                                  # Beemster -> Purmerend
             "GM0398": "GM1980", "GM0416": "GM1980",                              # Dijk en Waard
             "GM0457": "GM0363",                                                  # Weesp -> Amsterdam
             "GM0501": "GM1992", "GM0530": "GM1992", "GM0614": "GM1992",          # Voorne aan Zee
             "GM0756": "GM1982", "GM1684": "GM1982", "GM0786": "GM1982", "GM0815": "GM1982", "GM1702": "GM1982",  # Land van Cuijk
             "GM0788": "GM0865",                                                  # Haaren (split; assigned to Vught)
             "GM0856": "GM1991", "GM1685": "GM1991"}                              # Maashorst
is_nl = cw["cntr_code"] == "NL"
cw.loc[is_nl, "unit"] = "NL_" + cw.loc[is_nl, "gisco_id"].str[3:].map(lambda c: NL_MERGED.get(c, c))
# Germany: Gemeinde (8-digit AGS) -> Kreis (5 digits). Eisenach (16056) merged into Wartburgkreis (16063) in 2021;
# Trier-Saarburg (07235) is registered together with the city of Trier (07211).
is_de = cw["cntr_code"] == "DE"
kreis = cw.loc[is_de, "gisco_id"].str[3:8].replace({"16056": "16063", "07235": "07211"})
cw.loc[is_de, "unit"] = "DE_" + kreis
# Switzerland: LAUs (mixed vintages, code CH_CHnnnn) -> 2025 communes via BFS correspondence table
cr = pd.read_csv(EXT / "ch/corr.csv", dtype=str)
term = set(cr["TerminalCode"])
to2025 = cr.groupby("InitialCode")["TerminalCode"].agg(lambda s: sorted(set(s))[0])
is_ch = cw["cntr_code"] == "CH"
code = cw.loc[is_ch, "gisco_id"].str[5:].str.lstrip("0")
cw.loc[is_ch, "unit"] = "CH_" + code.where(code.isin(term), code.map(to2025)).astype(str)
cw.to_csv(EXT / "lau_crosswalk.csv", index=False)
df["EV"] = df["BEV"] + df["PHEV"].fillna(0)
df["EV_priv"] = df["BEV_priv"] + df["PHEV_priv"].fillna(0)
df.to_csv(EXT / "obs_fleet_4c.csv", index=False, float_format="%.1f")

# match report against LAUs
lau = pd.read_csv(ROOT / "data/source/result_city.csv", usecols=["gisco_id", "cntr_code", "year", "pop"])
lau = lau[lau["year"] == 2023]
for c, g in df.groupby("cntr_code"):
    yrs = sorted(g["year"].unique())
    y = 2023 if 2023 in yrs else yrs[-1]
    ids = set(g.loc[g["year"] == y, "city"])
    proj = lau[lau["cntr_code"] == c].merge(cw[["gisco_id", "unit"]], on="gisco_id", how="left")
    hit = proj["unit"].isin(ids)
    print(f"{c}: years {yrs[0]}-{yrs[-1]}, LAUs in data {len(ids)}, panel LAUs {len(proj)}, matched {hit.sum()} "
          f"({proj.loc[hit, 'pop'].sum() / proj['pop'].sum() * 100:.1f}% of pop); "
          f"national {y}: EV {g.loc[g.year == y, 'EV'].sum():,.0f} / cars {g.loc[g.year == y, 'cars'].sum():,.0f}")
