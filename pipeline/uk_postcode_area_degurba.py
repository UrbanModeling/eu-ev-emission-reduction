"""DEGURBA population shares for UK postcode areas. Output: data/external/uk/postcode_area_degurba.csv"""
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_excel(ROOT / "data/external/degurba/EU-28-LAU-2019-NUTS-2016.xlsx", sheet_name="UK", dtype=str)
d.columns = [c.strip().upper() for c in d.columns]
d["pop"] = pd.to_numeric(d["POPULATION"], errors="coerce")
d["deg"] = pd.to_numeric(d["DEGURBA"], errors="coerce")
d = d.dropna(subset=["pop", "deg"])

PRED = {  # LAD created after the 2019 list -> predecessor LAUs
    "E06000058": ["E06000028", "E06000029", "E07000048"],                       # Bournemouth, Christchurch and Poole
    "E06000059": ["E07000049", "E07000050", "E07000051", "E07000052", "E07000053"],  # Dorset
    "E07000244": ["E07000205", "E07000206"],                                    # East Suffolk
    "E07000245": ["E07000201", "E07000204"],                                    # West Suffolk
    "E07000246": ["E07000190", "E07000191"],                                    # Somerset West and Taunton
    "E06000060": ["E07000004", "E07000005", "E07000006", "E07000007"],          # Buckinghamshire
    "E06000061": ["E07000150", "E07000152", "E07000153", "E07000156"],          # North Northamptonshire
    "E06000062": ["E07000151", "E07000154", "E07000155"],                       # West Northamptonshire
}
SCOT = {"Helensburgh and Lomond": "Argyll and Bute", "Argyll and Bute Islands": "Argyll and Bute",
        "Argyll and Bute Mainland": "Argyll and Bute", "North Ayrshire mainland": "North Ayrshire",
        "Arran and Cumbrae": "North Ayrshire", "Ross and Cromarty": "Highland", "Caithness and Sutherland": "Highland",
        "Inverness and Nairn": "Highland", "Badenoch and Strathspey": "Highland", "Lochaber": "Highland",
        "Skye and Lochalsh": "Highland", "West Moray": "Moray", "North East Moray": "Moray"}


def shares(rows):
    s = rows.groupby("deg")["pop"].sum()
    s = s / s.sum()
    return pd.Series({"city": s.get(1, 0.0), "town": s.get(2, 0.0), "rural": s.get(3, 0.0)})


lad = {code: shares(g) for code, g in d[~d["LAU CODE"].str.startswith("S30")].groupby("LAU CODE")}
for new, olds in PRED.items():
    lad[new] = shares(d[d["LAU CODE"].isin(olds)])
scot = d[d["LAU CODE"].str.startswith("S30")].copy()
scot["council"] = scot["LAU NAME NATIONAL"].str.strip().map(lambda n: SCOT.get(n, n))
scot_by_name = {n: shares(g) for n, g in scot.groupby("council")}

with zipfile.ZipFile(ROOT / "data/raw/uk_mot/pcd_lad_may2023.zip") as z:
    x = pd.read_csv(z.open("PCD_OA21_LSOA21_MSOA21_LAD_MAY23_UK_LU.csv"), encoding="latin-1",
                    usecols=["pcds", "doterm", "usertype", "ladcd", "ladnm"], dtype=str)
x = x[x["doterm"].isna() & (x["usertype"] == "0")]
x["area"] = x["pcds"].str.extract(r"^([A-Z]{1,2})")[0]
lads = x[["ladcd", "ladnm"]].drop_duplicates().set_index("ladcd")["ladnm"]
rows = []
for code, name in lads.items():
    s = lad.get(code)
    if s is None and str(code).startswith("S12"):
        s = scot_by_name.get(str(name).replace("&", "and").strip())
    if s is not None:
        rows.append(s.rename(code))
lad_tab = pd.DataFrame(rows)
x = x.join(lad_tab, on="ladcd")
miss = x.loc[x["city"].isna(), "ladnm"].value_counts()
print("postcodes without DEGURBA:", int(miss.sum()), "of", len(x), dict(miss.head(8)))
a = x.dropna(subset=["city"]).groupby("area")[["city", "town", "rural"]].mean()
a["n_postcodes"] = x.groupby("area").size()
a["class"] = a[["city", "town", "rural"]].idxmax(axis=1)
a.to_csv(ROOT / "data/external/uk/postcode_area_degurba.csv", float_format="%.4f")
print(a["class"].value_counts().to_dict())
print(a.loc[["DD", "G", "EH", "M", "SW", "TR", "LD", "IV"]].round(2))
