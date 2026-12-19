"""Extended Data Figs 2 (analysis units) and 3 (national composition of savings).
Outputs: paper/figures/EDFig2.png, EDFig3.png"""
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
MM = 1 / 25.4
BLUE, ORANGE, AQUA = "#2b62a3", "#e0674a", "#1d9a80"
INK, INK2, MUTED, GRID, LIGHT = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#ebebeb", "#d6d4cf"
DEG_COL = {1: BLUE, 2: ORANGE, 3: AQUA}
DEG_LAB = {1: "Cities", 2: "Towns and suburbs", 3: "Rural areas"}
NAMES = {"SE": "Sweden", "NO": "Norway", "DK": "Denmark", "FI": "Finland", "NL": "Netherlands", "CH": "Switzerland",
         "DE": "Germany", "UK": "United Kingdom", "FR": "France", "IT": "Italy", "ES": "Spain"}
PRIV5 = ["DK", "NL", "CH", "UK", "FR"]
mpl.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.default": "regular",
})


def letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def logfmt(ax):
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


u = pd.read_csv(ROOT / "data/observed_units_2023_private.csv")
deg = pd.read_csv(ROOT / "data/external/unit_degurba.csv")[["cntr_code", "unit", "degurba"]]
u = u.merge(deg, on=["cntr_code", "unit"], how="left")
geo = gpd.read_file(ROOT / "data/units_geom.gpkg")
BORDERS = gpd.read_file(ROOT / "data/boundary/eu14_country_borders.gpkg").to_crs(3035)

# ================================================================== ED Fig 2: analysis units
fig = plt.figure(figsize=(183 * MM, 110 * MM))
gs = GridSpec(1, 3, width_ratios=[1.45, 0.55, 0.55], wspace=0.12, left=0.0, right=0.98, top=0.95, bottom=0.1)
ax = fig.add_subplot(gs[0])
m = geo.merge(u[["cntr_code", "unit", "degurba"]], on=["cntr_code", "unit"], how="left")
m["col"] = m["degurba"].map(DEG_COL).fillna(LIGHT)
m.plot(ax=ax, color=m["col"], linewidth=0)
BORDERS.boundary.plot(ax=ax, color=INK2, linewidth=0.35)
ax.set_xlim(2.65e6, 5.95e6)
ax.set_ylim(1.38e6, 5.25e6)
ax.set_axis_off()
ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=5, color=DEG_COL[k], label=DEG_LAB[k]) for k in [1, 2, 3]],
          loc="upper left", bbox_to_anchor=(0.05, 0.92), handletextpad=0.3)
letter(ax, "a", x=0.05, y=0.97)

g = u.groupby("cntr_code").agg(n=("unit", "size"), medpop=("pop", "median"))
order = g.sort_values("n").index
y = np.arange(len(order))
for j, (col, lab, let, xl, xt) in enumerate([("n", "Analysis units", "b", (50, 60000), [100, 1000, 10000]),
                                               ("medpop", "Median residents per unit", "c", (300, 5e5), [1e3, 1e4, 1e5])]):
    ax = fig.add_subplot(gs[1 + j])
    for i, c in enumerate(order):
        ax.axhline(i, color=GRID, lw=0.4, zorder=0)
        priv = c in PRIV5
        ax.plot(g.at[c, col], i, "o", ms=4, color=BLUE if priv else "white", mec=BLUE, mew=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(*xl)
    ax.set_xticks(xt)
    logfmt(ax)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[c] for c in order] if j == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel(lab)
    letter(ax, let, x=-0.55 if j == 0 else 0.0, y=1.0)
    if j == 0:
        axb = ax
axb.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, color=BLUE, mec=BLUE, label="Private keepers\nseparable"),
                   Line2D([], [], marker="o", ls="", ms=4, color="white", mec=BLUE, mew=0.9, label="All keepers only")],
          loc="lower right", bbox_to_anchor=(1.0, 0.0), handletextpad=0.2)
fig.savefig(OUT / "EDFig2.png")
plt.close(fig)

# ================================================================== ED Fig 3: national composition
n = u.groupby("cntr_code").agg(EV=("EV", "sum"), pop=("pop", "sum"), sav=("sav_t", "sum"), ci=("CI_consumed", "median"))
n["ev_k"] = n["EV"] / n["pop"] * 1e3
n["t_ev"] = n["sav"] / n["EV"]
n["kg"] = n["sav"] / n["pop"] * 1e3
n = n.sort_values("kg")
fig = plt.figure(figsize=(183 * MM, 56 * MM))
gs = GridSpec(1, 4, wspace=0.12, left=0.115, right=0.985, top=0.85, bottom=0.12)
panels = [("ev_k", "EVs per 1,000 residents", True, (2, 200), [3, 10, 30, 100], BLUE),
          ("ci", "Grid intensity\n(g CO$_2$e per kWh consumed)", False, (0, 420), [0, 200, 400], MUTED),
          ("t_ev", "Net savings per EV\n(t CO$_2$e per year)", False, (0.6, 2.1), [1, 1.5, 2], ORANGE),
          ("kg", "Net savings per resident\n(kg CO$_2$e per year)", True, (2, 400), [3, 10, 30, 100, 300], AQUA)]
for j, (col, lab, log, xl, xt, c) in enumerate(panels):
    ax = fig.add_subplot(gs[j])
    for i, k in enumerate(n.index):
        ax.axhline(i, color=GRID, lw=0.4, zorder=0)
    ax.hlines(range(len(n)), xl[0], n[col], color=c, lw=1.0, alpha=0.5, zorder=1)
    ax.plot(n[col], range(len(n)), "o", ms=4, color=c, mec="white", mew=0.5, zorder=3)
    if log:
        ax.set_xscale("log")
    ax.set_xlim(*xl)
    ax.set_xticks(xt)
    if log:
        logfmt(ax)
    ax.set_yticks(range(len(n)))
    ax.set_yticklabels([NAMES[k] + (" (2026)" if k == "FI" else "") for k in n.index] if j == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(n) - 0.3)
    ax.set_title(lab, fontsize=7, pad=4, linespacing=1.1)
    letter(ax, "abcd"[j], x=0.0, y=1.08)
fig.savefig(OUT / "EDFig3.png")
plt.close(fig)
print("saved EDFig2.png, EDFig3.png")
