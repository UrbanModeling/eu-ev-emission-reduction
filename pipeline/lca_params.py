"""Life cycle parameters (Bieker 2021, ICCT; Hill et al. 2020, Ricardo)."""
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/reference"  # country-year reference tables

# use phase
L = 12_500        # km/vehicle/yr
ETA_ELE = 0.205   # kWh/km; ICCT Table A.2 has 20.6 kWh/100 km including charging losses
H_CONS = 0.01     # kg H2/km; ICCT Table A.2 has 1.0 kg/100 km
CI_H2 = 30_000    # gCO2e/kg H2
WLTP_CORR = 1.21  # applied to EF_FUEL for years <= 2016


def utility_factor(year):
    """PHEV electric share: 0.50 up to 2017, linear to 0.75 in 2030."""
    return min(0.50 + max(0, year - 2017) * 0.25 / 13, 0.75)


@dataclass(frozen=True)
class LCA:
    # 225,000 km is the Ricardo lifetime; at L = 12,500 km/yr it equals the 18-year ICCT life.
    lifetime_km: float = 225_000
    # Glider and powertrain production plus recycling, tCO2e/vehicle (ICCT Table A.1).
    glider_t: dict = field(default_factory=lambda: {"ICEV": 7.2, "PHEV": 7.9, "BEV": 6.5, "FCEV": 6.5})
    # Battery capacity, kWh (ICCT Table 2.4, Europe lower medium). No replacement, no recycling credit.
    battery_kwh: dict = field(default_factory=lambda: {"PHEV": 9.7, "BEV": 45.0})
    battery_kg_per_kwh: float = 60.0  # ICCT section 2.4, average battery used in Europe
    h2_system_t: float = 3.4          # ICCT section A.1, FCEV tank and fuel cell
    # Maintenance, gCO2e/km (ICCT section A.1; ICEV uses the gasoline value).
    maint_g_km: dict = field(default_factory=lambda: {"ICEV": 5.0, "PHEV": 5.0, "BEV": 4.0, "FCEV": 4.0})

    def embodied_t(self, kind):
        """Production and recycling burden, tCO2e/vehicle."""
        battery = self.battery_kwh.get(kind, 0.0) * self.battery_kg_per_kwh / 1000
        return self.glider_t[kind] + battery + (self.h2_system_t if kind == "FCEV" else 0.0)

    def cycle_g_km(self, kind):
        """Vehicle cycle (embodied amortised over lifetime_km, plus maintenance), gCO2e/km."""
        return self.embodied_t(kind) * 1e6 / self.lifetime_km + self.maint_g_km[kind]


BASE = LCA()

# Each scenario changes one thing relative to BASE, except the combined battery stress case.
SCENARIOS = {
    "base": BASE,
    "battery_54kg (ICCT EU NMC622)": replace(BASE, battery_kg_per_kwh=54.0),
    "battery_101kg (Ricardo upper)": replace(BASE, battery_kg_per_kwh=101.0),
    "battery_SUV_size (ICCT 70/13.8 kWh)": replace(BASE, battery_kwh={"PHEV": 13.8, "BEV": 70.0}),
    "battery_stress (101kg, 70/13.8 kWh)": replace(BASE, battery_kg_per_kwh=101.0, battery_kwh={"PHEV": 13.8, "BEV": 70.0}),
    "lifetime_150k_km (illustrative)": replace(BASE, lifetime_km=150_000),
    "lifetime_243k_km (ICCT)": replace(BASE, lifetime_km=243_000),
    "lifetime_300k_km (illustrative)": replace(BASE, lifetime_km=300_000),
}


PHEV_TEST_G_KM = 38.0  # WLTP type-approval PHEV CO2; ICCT/Fraunhofer report 37-39 g/km
WTT = 1.21             # the upstream multiplier already inside EF_FUEL
MEAN_OF_ALL = {"Norway"}                             # EF_FUEL equals the mean of the 11 EU countries
MEAN_OF_THREE = {"Switzerland": ["Austria", "France", "Germany"]}  # EF_FUEL equals this mean


def icev_only_factors(fuel, stock, phev_test=PHEV_TEST_G_KM):
    """Conventional car factor with BEVs and PHEVs removed from the new car average."""
    reg = pd.read_csv(REF / "eurostat_new_car_registrations.csv")
    stock = stock.sort_values(["region", "year"]).copy()
    for kind in ["BEV", "PHEV"]:
        stock[f"added_{kind}"] = stock.groupby("region")[kind].diff().clip(lower=0)
    reg = reg.merge(stock[["region", "year", "added_BEV", "added_PHEV"]], on=["region", "year"], how="left", validate="one_to_one")
    plug_in = reg[["ELC_PET_PI", "ELC_DIE_PI"]].sum(axis=1, min_count=1)
    reg["s_bev"] = (reg["ELC"].fillna(reg["added_BEV"]).fillna(0) + reg["HYD_FCELL"].fillna(0)) / reg["TOTAL"]
    reg["s_phev"] = plug_in.fillna(reg["added_PHEV"]).fillna(0) / reg["TOTAL"]
    out = fuel.merge(reg[["region", "year", "s_bev", "s_phev"]], on=["region", "year"], how="left", validate="one_to_one")
    out[["s_bev", "s_phev"]] = out[["s_bev", "s_phev"]].fillna(0)
    out["EF_ICEV"] = (out["EF_FUEL"] - out["s_phev"] * phev_test * WTT) / (1 - out["s_bev"] - out["s_phev"])
    wide = out.pivot(index="year", columns="region", values="EF_ICEV")
    donors = [c for c in wide.columns if c not in MEAN_OF_ALL and c not in MEAN_OF_THREE and c != "United Kingdom"]
    for region in MEAN_OF_ALL:
        wide[region] = wide[donors].mean(axis=1)
    for region, members in MEAN_OF_THREE.items():
        wide[region] = wide[members].mean(axis=1)
    return wide.stack().rename("EF_ICEV").reset_index()


def load_td_losses():
    """Grid T&D loss share by country. CI_electric is per kWh generated, so divide by (1 - loss)."""
    return pd.read_csv(REF / "td_losses.csv").set_index("region")["td_loss"]
