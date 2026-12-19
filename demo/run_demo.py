"""Demo: national net life cycle savings per EV, 2023, from the small public tables in demo/data.

Reproduces Supplementary Table 15 with the same code as the full workflow (pipeline/lca_params.py).
Usage: python demo/run_demo.py
"""
import sys
from pathlib import Path

import pandas as pd

DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO.parent / "pipeline"))
import lca_params as lp  # noqa: E402

lp.REF = DEMO / "data"
YEAR = 2023
KINDS = ["BEV", "PHEV", "FCEV"]

fac = pd.read_csv(DEMO / "data/country_year_emission_factors.csv")
stock = pd.read_csv(DEMO / "data/national_ev_stock.csv")

fac.loc[fac["year"] <= 2016, "EF_FUEL"] *= lp.WLTP_CORR
fac = fac.merge(lp.icev_only_factors(fac[["region", "year", "EF_FUEL"]], stock), on=["region", "year"])
df = fac[fac["year"] == YEAR].merge(stock, on=["region", "year"])
df["CI_consumed"] = df["CI_electric"] / (1 - df["region"].map(lp.load_td_losses()))

# use phase and vehicle cycle, g CO2e/km
uf = lp.utility_factor(YEAR)
ci = lp.ETA_ELE * df["CI_consumed"]
use = {"ICEV": df["EF_ICEV"], "BEV": ci, "PHEV": uf * ci + (1 - uf) * df["EF_ICEV"], "FCEV": lp.H_CONS * lp.CI_H2}
total = {k: use[k] + lp.BASE.cycle_g_km(k) for k in ["ICEV"] + KINDS}

n_ev = df[KINDS].sum(axis=1)
saved_t = sum(df[k] * (total["ICEV"] - total[k]) for k in KINDS) * lp.L / 1e6

out = pd.DataFrame({
    "country": df["region"],
    "grid_consumed_g_kwh": df["CI_consumed"].round(0),
    "icev_use_g_km": df["EF_ICEV"].round(0),
    "bev_saving_g_km": (total["ICEV"] - total["BEV"]).round(1),
    "phev_saving_g_km": (total["ICEV"] - total["PHEV"]).round(1),
    "saving_per_ev_t_yr": (saved_t / n_ev).round(2),
})

(DEMO / "output").mkdir(exist_ok=True)
out.to_csv(DEMO / "output/savings_per_ev_2023.csv", index=False)
print(out.to_string(index=False))

expected = pd.read_csv(DEMO / "expected_output.csv")
diff = out.merge(expected, on="country", suffixes=("", "_expected"))
diff = (diff["saving_per_ev_t_yr"] - diff["saving_per_ev_t_yr_expected"]).abs().max()
print(f"\nMax difference from expected output: {diff:.3f} t per EV and year")
print("Demo OK" if diff < 0.01 else "Demo output differs from expected")
