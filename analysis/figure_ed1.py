"""Extended Data Fig. 1: study framework. Output: paper/figures/EDFig1.png"""
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
MM = 1 / 25.4
BLUE, ORANGE, AQUA, YELLOW = "#2b62a3", "#e0674a", "#1d9a80", "#d4961e"
INK, INK2, MUTED, LIGHT = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#d6d4cf"
SEQ_B = LinearSegmentedColormap.from_list("seqb", ["#e3ecf6", "#8eb0d6", "#4f84bf", "#2b62a3", "#163d6e"])
SEQ_A = LinearSegmentedColormap.from_list("seqa", ["#e2f2ee", "#9fd3c5", "#4fae97", "#1d9a80", "#0f5c4c"])
mpl.rcParams.update({"font.family": "Arial", "font.size": 7, "text.color": INK, "savefig.dpi": 300,
                     "axes.linewidth": 0.5, "axes.edgecolor": INK2})

# ------------------------------------------------------------------ data
u = pd.read_csv(ROOT / "data/observed_units_2023_private.csv")
ua = pd.read_csv(ROOT / "data/observed_units_2023.csv")
geo = gpd.read_file(ROOT / "data/units_geom.gpkg")
BORDERS = gpd.read_file(ROOT / "data/boundary/eu14_country_borders.gpkg").to_crs(3035)
m = geo.merge(u[["cntr_code", "unit", "EV_share", "kg_per_cap"]], on=["cntr_code", "unit"], how="left")
EXT = (2.65e6, 5.95e6, 1.38e6, 5.25e6)

W, H = 183, 92
fig = plt.figure(figsize=(W * MM, H * MM))
canvas = fig.add_axes([0, 0, 1, 1])
canvas.set_xlim(0, W)
canvas.set_ylim(0, H)
canvas.axis("off")


def axmm(x, y, w, h):
    """Axes placed in millimetres from the lower left corner."""
    return fig.add_axes([x / W, y / H, w / W, h / H])


def head(x, w, title, col, top=89):
    canvas.text(x, top, title, fontsize=7, fontweight="bold", va="top")
    canvas.plot([x, x + w], [top - 4, top - 4], color=col, lw=1.6, solid_capstyle="butt")


def note(x, y, s, **k):
    canvas.text(x, y, s, fontsize=7, va="top", linespacing=1.25, **k)


def arrow(p, q, **k):
    canvas.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.8, shrinkA=0, shrinkB=0, **k))


def europe(ax, col, cmap, norm):
    m.plot(ax=ax, column=col, cmap=cmap, norm=norm, linewidth=0, missing_kwds={"color": LIGHT})
    BORDERS.boundary.plot(ax=ax, color=INK2, linewidth=0.25)
    ax.set_xlim(*EXT[:2])
    ax.set_ylim(*EXT[2:])
    ax.set_axis_off()


X = [2, 47, 92, 132]
# ------------------------------------------------------------------ 1 observed fleets
head(X[0], 38, "Observed fleets", BLUE)
europe(axmm(X[0], 34, 38, 46), "EV_share", SEQ_B, LogNorm(0.005, 0.3))
note(X[0], 32, "National registers, 11 countries\nAbout 55,000 municipalities\nBEV and PHEV stock, end of 2023\nPrivate keepers in 5 countries")

# ------------------------------------------------------------------ 2 net savings per km (schematic)
head(X[1], 38, "Life cycle assessment", ORANGE)
ax = axmm(X[1] + 4, 41, 30, 38)
ice = {"Vehicle cycle": 37.0, "Use phase": 150}
ev = {"Vehicle cycle": 44.9, "Use phase": 50}
for i, d in enumerate([ice, ev]):
    ax.bar(i, d["Vehicle cycle"], 0.55, color=MUTED, lw=0)
    ax.bar(i, d["Use phase"], 0.55, bottom=d["Vehicle cycle"], color=ORANGE if i == 0 else BLUE, lw=0)
top_i, top_e = sum(ice.values()), sum(ev.values())
ax.plot([1.35, 1.35], [top_e, top_i], color=INK, lw=0.6)
ax.plot([0.3, 1.42], [top_i, top_i], color=INK, lw=0.4, ls=(0, (2, 1.5)))
ax.text(1.45, (top_e + top_i) / 2, "Δ", fontsize=8, fontweight="bold", va="center")
ax.text(1.45, (top_e + top_i) / 2 - 16, "net saving\nper km", fontsize=7, va="top", linespacing=1.0)
ax.text(-0.38, 37 / 2, "Vehicle\ncycle", fontsize=7, ha="right", va="center", linespacing=1.0)
ax.text(-0.38, 37 + 75, "Use\nphase", fontsize=7, ha="right", va="center", linespacing=1.0)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Conventional\ncar", "EV"], fontsize=7, linespacing=1.0)
ax.set_yticks([])
ax.set_xlim(-0.45, 2.1)
ax.set_ylim(0, 200)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
note(X[1], 32, "Use phase: grid intensity (Ember),\nnew car emissions (Eurostat)\nVehicle cycle: production, battery,\nend of life; by country and year")

# ------------------------------------------------------------------ 3 LEVES database
head(X[2], 36, "LEVES database", AQUA)
europe(axmm(X[2], 34, 36, 46), "kg_per_cap", SEQ_A, LogNorm(2, 300))
note(X[2], 32, "Savings = EVs × mileage × Δ\nTotal, per EV and per resident\nEvery analysis unit")

# ------------------------------------------------------------------ 4 analyses: one glyph per main figure
head(X[3], 49, "Analyses within countries", YELLOW)
GW, GH = 21, 15
pos = [(X[3], 58), (X[3] + 27, 58), (X[3], 31), (X[3] + 27, 31)]


def glyph(k, title, ref):
    x, y = pos[k]
    canvas.text(x, y + GH + 6.5, title, fontsize=7, va="top", linespacing=1.0)
    a = axmm(x + 1, y, GW, GH)
    for s in ["top", "right"]:
        a.spines[s].set_visible(False)
    a.set_xticks([])
    a.set_yticks([])
    return a


# Fig 1: per-resident savings by country (three countries as ridgelines)
a = glyph(0, "Between\ncountries", "Fig. 1")
grid = np.linspace(-0.5, 3.3, 200)
for i, (c, col) in enumerate([("IT", "#c9d8ea"), ("FR", "#4f84bf"), ("NO", "#163d6e")]):
    g = u[(u["cntr_code"] == c) & (u["kg_per_cap"] > 0)]
    x, w = np.log10(g["kg_per_cap"]), g["pop"] / g["pop"].sum()
    d = (w.values[None, :] * np.exp(-0.5 * ((grid[:, None] - x.values[None, :]) / 0.08) ** 2)).sum(1)
    a.fill_between(grid, i * 0.8, i * 0.8 + d / d.max(), color=col, lw=0)
a.set_xlim(-0.5, 3.3)
a.set_ylim(0, 2.8)

# Fig 2: UK, EV share of all cars against private cars
a = glyph(1, "Company\ncars", "Fig. 2")
ka = ua[ua["cntr_code"] == "UK"].set_index("unit")["EV_share"]
kp = u[u["cntr_code"] == "UK"].set_index("unit")["EV_share"]
kp, ka = kp.align(ka, join="inner")
a.scatter(kp, ka, s=1.2, color=ORANGE, lw=0)
a.plot([0.004, 0.6], [0.004, 0.6], color=INK, lw=0.5, ls=(0, (2, 1.5)))
a.set_xscale("log")
a.set_yscale("log")
a.set_xlim(0.005, 0.13)
a.set_ylim(0.005, 0.6)
a.minorticks_off()
a.set_xticks([])
a.set_yticks([])

# Fig 3: median per-resident savings relative to national, by class
a = glyph(2, "Cities, towns,\nrural areas", "Fig. 3")
a.bar([0, 1, 2], [0.74, 1.09, 0.98], 0.6, color=[BLUE, ORANGE, AQUA], lw=0)
a.axhline(1, color=INK, lw=0.5, ls=(0, (2, 1.5)))
a.set_ylim(0, 1.25)
a.set_xlim(-0.6, 2.6)

# Fig 4: electric share across income deciles (median of countries)
a = glyph(3, "Income and\ntrends", "Fig. 4")
inc = u[u["income"].notna() & (u["cars"] > 0)].copy()
inc["pct"] = inc.groupby("cntr_code")["income"].rank(pct=True)
inc["dec"] = np.minimum((inc["pct"] * 10).astype(int), 9)
cur = inc.groupby(["cntr_code", "dec"]).apply(lambda h: h["EV"].sum() / h["cars"].sum(), include_groups=False).unstack()
cur = cur.div(inc.groupby("cntr_code").apply(lambda h: h["EV"].sum() / h["cars"].sum(), include_groups=False), axis=0)
a.plot(range(1, 11), cur.median(), color=BLUE, lw=1.2)
a.axhline(1, color=INK, lw=0.5, ls=(0, (2, 1.5)))
a.set_yscale("log")
a.minorticks_off()
a.set_yticks([])
a.set_xlim(0.5, 10.5)

# ------------------------------------------------------------------ supporting data, feeding the analyses
YS = 6
canvas.text(X[0], YS + 6.5, "Validation", fontsize=7, fontweight="bold", va="bottom")
canvas.plot([X[0], 125], [YS + 5, YS + 5], color=INK2, lw=0.5)
note(X[0], YS + 3, "Alternative urban classes: functional\nurban areas, density quintiles")
note(X[1], YS + 3, "Observed mileage: UK MOT,\nNetherlands, Norway")
note(X[2], YS + 3, "Life cycle refinements: real-world\nfuel use, PHEV use, battery size")
arrow((126, YS + 5), (X[3] + 24, 26), connectionstyle="angle,angleA=0,angleB=90,rad=0")

# arrows along the main flow
for x0, x1 in [(41.5, 46), (86.5, 91), (129, 131)]:
    arrow((x0, 86), (x1, 86))

fig.savefig(OUT / "EDFig1.png")
print("saved EDFig1.png")
