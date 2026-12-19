"""Dissolve LAU polygons to analysis units for maps. Output: data/units_geom.gpkg"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C11 = ["SE", "NO", "DK", "FI", "NL", "CH", "DE", "UK", "FR", "IT", "ES"]

g = gpd.read_file(ROOT / "data/boundary/eu14_city.gpkg")[["GISCO_ID", "geometry"]]
g = g[g["GISCO_ID"].str[:2].isin(C11)].to_crs(3035)
cw = pd.read_csv(ROOT / "data/external/lau_crosswalk.csv")[["gisco_id", "unit"]]
g = g.merge(cw, left_on="GISCO_ID", right_on="gisco_id", how="left")
g["unit"] = g["unit"].fillna(g["GISCO_ID"])
g["cntr_code"] = g["unit"].str[:2]
g["geometry"] = g.geometry.buffer(0)
u = g.dissolve(by=["cntr_code", "unit"], as_index=False)[["cntr_code", "unit", "geometry"]]
u["geometry"] = u.geometry.simplify(300, preserve_topology=True)
u.to_file(ROOT / "data/units_geom.gpkg", driver="GPKG")
print(len(u), "units;", u.groupby("cntr_code").size().to_dict())
