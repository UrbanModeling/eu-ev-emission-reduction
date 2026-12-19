"""Official municipal income by analysis unit (measures differ by country; compared within countries only).
Output: data/income/income_units.csv"""
import glob
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INC = ROOT / "data/income"
EXT = ROOT / "data/external"
out = []


def add(cc, unit, val, measure, year):
    out.append(pd.DataFrame({"cntr_code": cc, "unit": unit, "income": pd.to_numeric(val, errors="coerce"), "measure": measure, "year": year}))


# SE, NO (already downloaded with the Nordic fleet data)
se = pd.read_csv(ROOT / "data/nordic/se_income.csv", dtype={"code": str})
se = se[se["year"] == 2023]
add("SE", "SE_" + se["code"], se["income_median_tkr"] * 1e3, "median net income 20-64 (SEK)", 2023)
no = pd.read_csv(ROOT / "data/nordic/no_income.csv", dtype={"code": str})
no = no[no["year"] == 2023]
add("NO", "NO_" + no["code"], no["income_median_nok"], "median household income after tax (NOK)", 2023)

# DK
dk = pd.read_csv(INC / "dk/indkp101_2023.csv", sep=";", dtype=str)
dk["code"] = dk["OMRÅDE"].str.split(" ").str[0]
dk = dk[(dk["code"].str.len() == 3) & ~dk["code"].str.match(r"^(000|08\d)$")]
add("DK", "DK_" + dk["code"], dk["INDHOLD"], "average disposable income per person (DKK)", 2023)

# FI (json-stat2)
d = json.loads((INC / "fi/tjt_14ww_2023.json").read_text(encoding="utf-8"))
area = d["dimension"][d["id"][0]]["category"]["index"]
areas = sorted(area, key=area.get)
nc = len(d["dimension"][d["id"][1]]["category"]["index"])
vals = np.array(d["value"], dtype=float).reshape(len(areas), nc, -1)[:, 0, 0]  # first content = equivalised median
fi = pd.DataFrame({"code": areas, "v": vals})
fi = fi[fi["code"].str.startswith("KU")]
add("FI", "FI_" + fi["code"].str[2:], fi["v"], "median disposable income per consumption unit (EUR)", 2023)

# NL
nl = pd.DataFrame(json.loads((INC / "nl/kwb2023_85618NED.json").read_text(encoding="utf-8"))["value"])
nl["code"] = nl["WijkenEnBuurten"].str.strip()
add("NL", "NL_" + nl["code"], nl["GemiddeldInkomenPerInwoner_81"] * 1e3, "average income per inhabitant (EUR)", 2021)

# CH: sum taxable income and taxpayers, map 2021 communes to 2025, then divide
f = INC / "ch/estv_dbst_np_gden_2021_normalfall.xlsx"
n = pd.read_excel(f, sheet_name="511", header=2)
s = pd.read_excel(f, sheet_name="512", header=2)
tot = [c for c in n.columns if str(c).startswith("Total")][0]
ch = pd.DataFrame({"code": pd.to_numeric(n["Gemeinde ID"], errors="coerce"), "n": pd.to_numeric(n[tot], errors="coerce"),
                   "inc": pd.to_numeric(s[[c for c in s.columns if str(c).startswith("Total")][0]], errors="coerce")}).dropna()
ch["code"] = ch["code"].astype(int).astype(str)
cr = pd.read_csv(EXT / "ch/corr.csv", dtype=str)
term = set(cr["TerminalCode"])
to25 = cr.groupby("InitialCode")["TerminalCode"].agg(lambda x: sorted(set(x))[0])
ch["c25"] = ch["code"].where(ch["code"].isin(term), ch["code"].map(to25))
ch = ch.dropna(subset=["c25"]).groupby("c25")[["n", "inc"]].sum()
add("CH", "CH_" + ch.index, ch["inc"] / ch["n"], "taxable income per taxpayer, federal tax normal cases (CHF)", 2021)

# DE
de = pd.read_excel(INC / "de/vgrdl_r2b3_bs2024.xlsx", sheet_name="2.4", header=4)
de = de[pd.to_numeric(de["NUTS 3"], errors="coerce") == 3]
key = pd.to_numeric(de["Regional-schlüssel"], errors="coerce").dropna().astype(int).astype(str).str.zfill(5)
add("DE", "DE_" + key.values, de.loc[key.index, 2023].values, "disposable household income per inhabitant (EUR)", 2023)

# UK: Table 3 of each ITL1 workbook; Scottish codes matched by council name
uk_rows = []
for p in sorted(glob.glob(str(INC / "uk/*.xlsx"))):
    t = pd.read_excel(p, sheet_name="Table 3", header=None)
    hdr = t.index[t.astype(str).apply(lambda r: r.str.contains("LAD code|LA code", case=False).any(), axis=1)][0]
    t.columns = [str(c).strip() for c in t.iloc[hdr]]
    t = t.iloc[hdr + 1:]
    code_col = [c for c in t.columns if "code" in c.lower()][-1]
    name_col = [c for c in t.columns if "name" in c.lower()][-1]
    ycol = [c for c in t.columns if re.match(r"^2022", c)][0]
    uk_rows.append(t[[code_col, name_col, ycol]].set_axis(["code", "name", "v"], axis=1))
uk = pd.concat(uk_rows).dropna(subset=["code"])
units_uk = pd.read_csv(EXT / "lau_crosswalk.csv")
units_uk = set(units_uk.loc[units_uk["cntr_code"] == "UK", "unit"])
uk["unit"] = "UK_" + uk["code"].astype(str).str.strip()
v142 = pd.read_csv(EXT / "uk/veh0142_raw.csv", header=4, low_memory=False)
s12 = v142[v142["ONS Code"].astype(str).str.startswith("S12")][["ONS Code", "ONS Geography"]].drop_duplicates()
s12_by_name = {str(nm).replace("&", "and").strip(): "UK_" + c for c, nm in zip(s12["ONS Code"], s12["ONS Geography"])}
scot = uk["code"].astype(str).str.startswith("S12") & ~uk["unit"].isin(units_uk)
uk.loc[scot, "unit"] = uk.loc[scot, "name"].astype(str).str.replace("&", "and").str.strip().map(s12_by_name)
add("UK", uk["unit"], uk["v"], "GDHI per head (GBP)", 2022)

# FR
with zipfile.ZipFile(INC / "fr/base-cc-filosofi-2021-geo2024_csv.zip") as z:
    fr = pd.read_csv(z.open("cc_filosofi_2021_COM.csv"), sep=";", dtype=str)
add("FR", "FR_" + fr["CODGEO"], fr["MED21"], "median disposable income per consumption unit (EUR)", 2021)

# IT
with zipfile.ZipFile(INC / "it/Redditi_IRPEF_comunale_CSV_2022.zip") as z:
    it = pd.read_csv(z.open(z.namelist()[0]), sep=";", dtype=str, encoding="latin-1", index_col=False)
num = pd.to_numeric(it["Numero contribuenti"], errors="coerce")
amt = pd.to_numeric(it["Reddito imponibile - Ammontare in euro"], errors="coerce")
add("IT", "IT_" + it["Codice Istat Comune"].str.zfill(6), amt / num, "taxable income per taxpayer, IRPEF (EUR)", 2022)

# ES
if (INC / "es/ine_adrh_municipal_all.csv").exists():
    es = pd.read_csv(INC / "es/ine_adrh_municipal_all.csv", sep=";", dtype=str)
    es = es[es["Distritos"].isna() & es["Secciones"].isna() & (es["Periodo"] == "2023")
            & es["Indicadores de renta media y mediana"].str.startswith("Renta neta media por persona")]
    es["code"] = es["Municipios"].str[:5]
    val = pd.to_numeric(es["Total"].str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    add("ES", "ES_" + es["code"], val, "average net income per person (EUR)", 2023)
else:
    print("ES income not downloaded yet; skipped")

df = pd.concat(out, ignore_index=True).dropna(subset=["unit", "income"])
df = df[df["income"] > 0].groupby(["cntr_code", "unit", "measure", "year"], as_index=False)["income"].mean()
df.to_csv(INC / "income_units.csv", index=False, float_format="%.2f")

# match report against LAUs aggregated to analysis units
cw = pd.read_csv(EXT / "lau_crosswalk.csv")[["gisco_id", "cntr_code", "unit"]]
lau = pd.read_csv(ROOT / "data/source/result_city.csv", usecols=["gisco_id", "cntr_code", "year", "pop"])
lau = lau[lau["year"] == 2023].merge(cw[["gisco_id", "unit"]], on="gisco_id", how="left")
lau["unit"] = lau["unit"].fillna(lau["gisco_id"])
obs = lau[lau["cntr_code"].isin(df["cntr_code"].unique())].groupby(["cntr_code", "unit"], as_index=False)["pop"].sum()
m = obs.merge(df[["cntr_code", "unit", "income"]], on=["cntr_code", "unit"], how="left")
rep = m.groupby("cntr_code").apply(lambda g: pd.Series({"units": len(g), "matched": g["income"].notna().sum(),
                                                       "pop_pct": g.loc[g["income"].notna(), "pop"].sum() / g["pop"].sum() * 100}), include_groups=False)
print(rep.round(1).to_string())
