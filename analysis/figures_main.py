"""Main Figs 1-4. Output: paper/figures/Fig*_v2.png"""
import os
import time
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter
HALO = [pe.withStroke(linewidth=1.6, foreground='white')]

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "paper/tables"
OUT = ROOT / "paper/figures"
MM = 1 / 25.4

# muted palette, colour-blind safe
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2b62a3", "#e0674a", "#1d9a80", "#d4961e", "#9a5fa8"
INK, INK2, MUTED, GRID, LIGHT = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#ebebeb", "#d6d4cf"
DEG_COL = {1: BLUE, 2: ORANGE, 3: AQUA}
DEG_LAB = {1: "Cities", 2: "Towns and suburbs", 3: "Rural areas"}
NAMES = {"SE": "Sweden", "NO": "Norway", "DK": "Denmark", "FI": "Finland", "NL": "Netherlands", "CH": "Switzerland",
         "DE": "Germany", "UK": "United Kingdom", "FR": "France", "IT": "Italy", "ES": "Spain"}
PRIV5 = ["DK", "NL", "CH", "UK", "FR"]
DIV = LinearSegmentedColormap.from_list("div", ["#163d6e", "#2b62a3", "#8eb0d6", "#f2eee6", "#f0b39f", "#e0674a", "#8f2a19"])
SEQ_O = LinearSegmentedColormap.from_list("seqo", ["#fbe4da", "#f2b39b", "#e0674a", "#b9432a", "#6e2213"])
SEQ_B = LinearSegmentedColormap.from_list("seqb", ["#c9d8ea", "#8eb0d6", "#4f84bf", "#2b62a3", "#163d6e"])

mpl.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial", "mathtext.bf": "Arial:bold", "mathtext.default": "regular", "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "legend.frameon": False,
    "legend.handlelength": 1.2,
})


def letter(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right", color=INK)


def save(fig, name):
    tmp = OUT / f"_{name}.tmp.png"
    fig.savefig(tmp)
    plt.close(fig)
    for _ in range(20):
        try:
            os.replace(tmp, OUT / f"{name}.png")
            return
        except OSError:
            time.sleep(1.5)
    print(f"could not replace {name}.png; new version at {tmp.name}")


def logfmt(ax, axis="both"):
    f = mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for a in ([ax.xaxis, ax.yaxis] if axis == "both" else [ax.xaxis if axis == "x" else ax.yaxis]):
        a.set_major_formatter(f)
        a.set_minor_formatter(mpl.ticker.NullFormatter())


def wkde(x, w, grid, bw):
    """Weighted Gaussian kernel density on a grid (x and grid in the same units)."""
    x, w = np.asarray(x), np.asarray(w, float)
    w = w / w.sum()
    return (w[None, :] * np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bw) ** 2)).sum(1) / (bw * np.sqrt(2 * np.pi))


def wq(x, w, q):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) / w.sum()
    return np.interp(q, c, x)


# ------------------------------------------------------------------ data
u_all = pd.read_csv(ROOT / "data/observed_units_2023.csv")
u_prv = pd.read_csv(ROOT / "data/observed_units_2023_private.csv")
unit_deg = pd.read_csv(ROOT / "data/external/unit_degurba.csv")[["cntr_code", "unit", "degurba"]]
u_prv = u_prv.merge(unit_deg, on=["cntr_code", "unit"], how="left")
u_all = u_all.merge(unit_deg, on=["cntr_code", "unit"], how="left")
geo = gpd.read_file(ROOT / "data/units_geom.gpkg")
BORDERS = gpd.read_file(ROOT / "data/boundary/eu14_country_borders.gpkg").to_crs(3035)
summ_p = pd.read_csv(TAB / "degurba_summary_private.csv", index_col=0)
summ_a = pd.read_csv(TAB / "degurba_summary.csv", index_col=0)


def unit_names():
    r = pd.read_csv(ROOT / "data/source/result_city.csv", usecols=["gisco_id", "muni_name", "year"])
    names = r[r["year"] == 2023].drop_duplicates("gisco_id").set_index("gisco_id")["muni_name"].to_dict()
    v = pd.read_csv(ROOT / "data/external/uk/veh0142_raw.csv", header=4, usecols=["ONS Code", "ONS Geography"], low_memory=False)
    names.update({"UK_" + c: n for c, n in zip(v["ONS Code"], v["ONS Geography"])})
    de = pd.read_excel(ROOT / "data/external/de/fz1_2024.xlsx", sheet_name="FZ1.2", header=None).iloc[9:, 3].dropna().astype(str)
    de = de[de.str.match(r"^\d{5} ")]
    names.update({"DE_" + t[:5]: t[6:].split(",")[0].title().replace("Ue", "ü").replace("Ae", "ä").replace("Oe", "ö") for t in de})
    cr = pd.read_csv(ROOT / "data/external/ch/corr.csv", dtype=str).drop_duplicates("TerminalCode")
    names.update({"CH_" + c: n for c, n in zip(cr["TerminalCode"], cr["TerminalName"])})
    names.update({"FI_091": "Helsinki", "NO_0301": "Oslo"})
    return names


NM = unit_names()


def nat_share(u):
    return u.groupby("cntr_code").apply(lambda g: g["EV"].sum() / g["cars"].sum(), include_groups=False)


BRK = [1 / 8, 1 / 4, 1 / 2, 2 / 3, 5 / 6, 6 / 5, 3 / 2, 2, 4, 8]
NORM = BoundaryNorm(np.log2(BRK), DIV.N)


def draw_map(ax, u, extent=None, lw=0.0):
    v = np.log2((u["EV_share"] / u["cntr_code"].map(nat_share(u))).clip(1 / 8, 8))
    m = geo[geo["cntr_code"].isin(u["cntr_code"].unique())].merge(u[["cntr_code", "unit"]].assign(v=v.values), on=["cntr_code", "unit"], how="left")
    m.plot(ax=ax, column="v", cmap=DIV, norm=NORM, linewidth=lw, edgecolor="white", missing_kwds={"color": LIGHT})
    if u["cntr_code"].nunique() == 1:
        gpd.GeoSeries([m.geometry.buffer(200).union_all().buffer(-200)], crs=m.crs).boundary.plot(ax=ax, color=INK2, linewidth=0.35)
    else:
        BORDERS.boundary.plot(ax=ax, color=INK2, linewidth=0.35)
    if extent:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_axis_off()


def map_cbar(fig, rect, label):
    cax = fig.add_axes(rect)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=DIV, norm=NORM, orientation="horizontal", ticks=np.log2(BRK), spacing="uniform")
    cb.ax.set_xticklabels(["⅛", "¼", "½", "⅔", "0.83", "1.2", "1.5", "2", "4", "8"])
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(length=1.5, width=0.3, labelsize=7)
    cb.set_label(label, fontsize=7, labelpad=1.5)


# ================================================================== Fig 1
fig = plt.figure(figsize=(183 * MM, 115 * MM))
gs = GridSpec(1, 2, width_ratios=[1.3, 1], wspace=0.12, left=0.0, right=0.985, top=0.96, bottom=0.11)
ax = fig.add_subplot(gs[0])
draw_map(ax, u_prv, extent=(2.65e6, 5.95e6, 1.38e6, 5.25e6))
letter(ax, "a", x=0.05, y=0.97)
map_cbar(fig, [0.05, 0.075, 0.42, 0.016], "Local EV share relative to the national share")

ax = fig.add_subplot(gs[1])
g0 = u_prv[(u_prv["kg_per_cap"] > 0) & (u_prv["pop"] > 0)].copy()
nat = g0.groupby("cntr_code").apply(lambda g: g["sav_t"].sum() / g["pop"].sum() * 1e3, include_groups=False).sort_values()
# variance of log per-resident savings (population-weighted): between- vs within-country
lx = np.log(g0["kg_per_cap"])
w = g0["pop"] / g0["pop"].sum()
mu = (w * lx).sum()
cm = g0.assign(lx=lx, w=w).groupby("cntr_code").apply(lambda g: (g["w"] * g["lx"]).sum() / g["w"].sum(), include_groups=False)
between = (w * (g0["cntr_code"].map(cm) - mu) ** 2).sum() / (w * (lx - mu) ** 2).sum()
grid = np.linspace(np.log10(0.3), np.log10(1500), 400)
cnorm = Normalize(np.log10(nat.min()) - 0.3, np.log10(nat.max()))
step = 1.0
for i, c in enumerate(nat.index):
    g = g0[g0["cntr_code"] == c]
    dens = wkde(np.log10(g["kg_per_cap"]), g["pop"], grid, 0.07)
    dens = dens / dens.max() * 1.1
    base = i * step
    col = SEQ_B(cnorm(np.log10(nat[c])))
    ax.fill_between(10 ** grid, base, base + dens, color=col, alpha=0.85, lw=0, zorder=10 - i * 0.01)
    ax.plot(10 ** grid, base + dens, color="white", lw=0.5, zorder=10 - i * 0.01)
    ax.plot([nat[c]] * 2, [base, base + 1.05], color=INK, lw=0.7, zorder=11)
    big = g.loc[g["pop"].idxmax()]
    ax.scatter(big["kg_per_cap"], base + 0.08, s=9, color="white", edgecolor=INK, lw=0.6, zorder=12)
    ax.text(big["kg_per_cap"] * 1.12, base + 0.1, NM.get(big["unit"], ""), ha="left", va="center", fontsize=7, color=INK,
            zorder=12, path_effects=HALO)
    ax.text(0.33, base + 0.08, NAMES[c], ha="left", va="bottom", fontsize=7, color=INK, zorder=12)
ax.set_xscale("log")
ax.set_xlim(0.3, 1500)
ax.set_xticks([1, 10, 100, 1000])
ax.set_xticklabels(["1", "10", "100", "1,000"])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_ylim(-0.3, len(nat) * step + 0.9)
ax.set_xlabel("Net life-cycle savings per resident, 2023 (kg CO$_2$e, log scale)")
ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
ax.text(0.98, 0.995, f"{between * 100:.0f}% of the variance in per-resident savings\nacross {len(g0):,} municipalities lies between countries",
        transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK)
ax.legend(handles=[Line2D([], [], color=INK, lw=0.6, label="National average"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=3, label="Largest municipality")],
          loc="lower right", bbox_to_anchor=(1.0, 0.02), fontsize=7)
letter(ax, "b", x=0.0, y=1.0)
save(fig, "Fig1_v2")

# ================================================================== Fig 2
fig = plt.figure(figsize=(183 * MM, 118 * MM))
gs = GridSpec(2, 3, width_ratios=[1.35, 0.55, 0.55], height_ratios=[1.15, 1], wspace=0.45, hspace=0.42,
              left=0.06, right=0.98, top=0.96, bottom=0.1)
a_ = u_all[u_all["cntr_code"] == "UK"].set_index("unit")
p_ = u_prv[u_prv["cntr_code"] == "UK"].set_index("unit")
d = pd.DataFrame({"all": a_["EV_share"] * 100, "priv": p_["EV_share"] * 100, "pop": a_["pop"], "EV": a_["EV"], "EVp": p_["EV"],
                  "comp": (1 - p_["EV"] / a_["EV"]) * 100}).dropna()
ax = fig.add_subplot(gs[:, 0])
xx = np.array([0.5, 50])
for f, lab in [(1, "1:1"), (2, "2×"), (4, "4×"), (8, "8×")]:
    ax.plot(xx, xx * f, color=INK2 if f == 1 else LIGHT, lw=0.7 if f == 1 else 0.5, zorder=1)
    xl = 11 if f == 1 else min(8.5, 55 / f)
    ax.text(xl, xl * f * 1.07, lab, fontsize=7, color=INK, ha="right", va="bottom")
evsize = lambda n: 6 + 0.3 * np.sqrt(n)
ds = d.sort_values("EV", ascending=False)
sc = ax.scatter(ds["priv"], ds["all"], s=evsize(ds["EV"]), c=ds["comp"], cmap=SEQ_O, vmin=20, vmax=100,
                edgecolor=INK, lw=0.6, zorder=3)
ax.legend(handles=[ax.scatter([], [], s=evsize(v), c="white", edgecolor=INK, lw=0.6, label=lab)
                   for v, lab in [(5e3, "5"), (2e4, "20"), (1e5, "100")]],
          title="EVs (thousand)", title_fontsize=7, loc="lower right", bbox_to_anchor=(0.98, 0.25), ncol=3,
          handletextpad=0.9, columnspacing=1.0, borderaxespad=0)
above2 = d[d["all"] > 2 * d["priv"]]
ax.text(0.03, 0.97, f"{len(above2)} areas more than doubled:\n{above2['EV'].sum() / d['EV'].sum() * 100:.0f}% of UK EVs, "
        f"{above2['pop'].sum() / d['pop'].sum() * 100:.0f}% of residents",
        transform=ax.transAxes, va="top", fontsize=7, color=INK)
top = d.assign(r=d["all"] / d["priv"]).nlargest(7, "r").sort_values("all", ascending=False)
for (unit, row), ly in zip(top.iterrows(), np.geomspace(34, 6.5, len(top))):
    ax.annotate(f"{NM.get(unit, unit)}  {row['comp']:.0f}%", xy=(row["priv"], row["all"]), xytext=(0.88, ly), fontsize=7,
                color=INK, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, shrinkB=2), zorder=6,
                path_effects=HALO)
nat_c = (1 - d["EVp"].sum() / d["EV"].sum()) * 100
ax.text(0.97, 0.03, f"UK: {nat_c:.0f}% of EVs registered to companies", transform=ax.transAxes, ha="right", fontsize=7, color=INK)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.8, 12)
ax.set_ylim(0.8, 60)
logfmt(ax)
ax.set_xticks([1, 2, 5, 10])
ax.set_yticks([1, 2, 5, 10, 20, 50])
ax.set_xlabel("EV share of privately kept cars (%)")
ax.set_ylabel("EV share of all cars (%)")
cax = ax.inset_axes([0.62, 0.17, 0.33, 0.025])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[20, 40, 60, 80, 100])
cb.set_label("Company-registered share of EVs (%)", fontsize=7, labelpad=1)
cb.ax.tick_params(labelsize=7, length=1.5)
cb.outline.set_linewidth(0.3)
letter(ax, "a", x=-0.08, y=1.0)

uk_ext = (3.15e6, 3.85e6, 3.05e6, 4.25e6)
for k, (u, lab, let) in enumerate([(u_all, "All keepers", "b"), (u_prv, "Private keepers", "c")]):
    ax = fig.add_subplot(gs[0, 1 + k])
    draw_map(ax, u[u["cntr_code"] == "UK"], extent=uk_ext, lw=0.1)
    ax.set_title(lab, fontsize=7, pad=0)
    letter(ax, let, x=0.08, y=0.98)
map_cbar(fig, [0.55, 0.535, 0.4, 0.012], "Local EV share relative to the national share")

ax = fig.add_subplot(gs[1, 1])
r = d.sort_values("comp", ascending=False).reset_index()
x = np.arange(1, len(r) + 1)
ax.fill_between(x, 0, r["comp"], color=ORANGE, alpha=0.85, lw=0, step="mid")
ax.fill_between(x, r["comp"], 100, color=BLUE, alpha=0.25, lw=0, step="mid")
ax.axhline(nat_c, color=INK, lw=0.5, ls=(0, (2, 2)))
ax.text(len(r) * 0.97, nat_c + 2, f"UK {nat_c:.0f}%", ha="right", va="bottom", fontsize=7, color=INK)
cum = r["EV"].cumsum() / r["EV"].sum()
k10 = (r["EV"] - r["EVp"]).iloc[:10].sum() / (r["EV"] - r["EVp"]).sum() * 100
ax.text(len(r) * 0.97, 92, f"top 10 areas hold\n{k10:.0f}% of company EVs", ha="right", va="top", fontsize=7, color=INK)
ax.set_xlim(1, len(r))
ax.set_ylim(0, 100)
ax.set_xticks([1, 100, 200, 300])
ax.set_xlabel("UK areas ranked by\ncompany share")
ax.set_ylabel("Share of local EVs (%)")
ax.text(15, 10, "company", fontsize=7, color="white", fontweight="bold")
ax.text(200, 68, "private", fontsize=7, color=BLUE, fontweight="bold")
letter(ax, "d", x=-0.25, y=1.02)

ax = fig.add_subplot(gs[1, 2])
o = summ_p.loc[PRIV5, "EVshare_ratio_city_rural"].sort_values().index
ra, rp = summ_a.loc[o, "EVshare_ratio_city_rural"], summ_p.loc[o, "EVshare_ratio_city_rural"]
for i, c in enumerate(o):
    ax.annotate("", xy=(rp[c], i), xytext=(ra[c], i), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7, mutation_scale=5))
ax.scatter(ra, range(len(o)), s=12, color=ORANGE, zorder=3, label="All keepers")
ax.scatter(rp, range(len(o)), s=12, color=BLUE, zorder=3, label="Private keepers")
ax.axvline(1, color=MUTED, lw=0.5, ls=(0, (2, 2)))
ax.set_yticks(range(len(o)))
ax.set_yticklabels([NAMES[c] for c in o], fontsize=7)
ax.set_xlim(0.9, 2.5)
ax.set_xticks([1, 1.5, 2, 2.5])
ax.set_xticklabels(["1", "1.5", "2", "2.5"])
ax.set_xlabel("EV share,\ncities / rural areas")
ax.legend(loc="center right", bbox_to_anchor=(1.05, 0.4), fontsize=7, handletextpad=0.2)
ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
letter(ax, "e", x=-0.45, y=1.02)
save(fig, "Fig2_v2")

# ================================================================== Fig 3
fig = plt.figure(figsize=(183 * MM, 120 * MM))
gs = GridSpec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1.05], wspace=0.24, hspace=0.5, left=0.065, right=0.985, top=0.95, bottom=0.12)
p5 = u_prv[u_prv["cntr_code"].isin(PRIV5) & (u_prv["cars"] > 50) & (u_prv["EV_share"] > 0) & u_prv["degurba"].notna()].copy()
natsh = nat_share(p5)
natcpc = p5.groupby("cntr_code").apply(lambda g: g["cars"].sum() / g["pop"].sum(), include_groups=False)
p5["rx"] = p5["cars_per_cap"] / p5["cntr_code"].map(natcpc)
p5["ry"] = p5["EV_share"] / p5["cntr_code"].map(natsh)
p5["rk"] = p5["rx"] * p5["ry"]          # EVs per resident relative to national = per-resident savings relative to national
MK = {1: "o", 2: "s", 3: "D"}

# a: where residents live in the plane of car ownership and electric share (population-weighted density by class)
ax = fig.add_subplot(gs[:, 0])
XL, YL = (0.25, 2.2), (0.25, 5)
ex = np.linspace(np.log10(XL[0]), np.log10(XL[1]), 241)
ey = np.linspace(np.log10(YL[0]), np.log10(YL[1]), 241)
cx, cy = 10 ** ((ex[:-1] + ex[1:]) / 2), 10 ** ((ey[:-1] + ey[1:]) / 2)


def mass_level(H, q):
    """Density threshold whose super-level set holds a share q of the mass."""
    v = np.sort(H.ravel())[::-1]
    return v[np.searchsorted(np.cumsum(v), q * v.sum())]


xs = np.geomspace(0.2, 3, 50)
for f in [0.5, 1, 2]:
    ax.plot(xs, f / xs, color=INK if f == 1 else MUTED, lw=0.8 if f == 1 else 0.5, ls="-" if f == 1 else (0, (3, 2)), zorder=4)
for k in [3, 2, 1]:
    h = p5[p5["degurba"] == k]
    H, _, _ = np.histogram2d(np.log10(h["rx"]), np.log10(h["ry"]), bins=[ex, ey], weights=h["pop"])
    H = gaussian_filter(H, sigma=(14, 9)).T
    l90, l50 = mass_level(H, 0.9), mass_level(H, 0.5)
    ax.contourf(cx, cy, H, levels=[l90, l50, H.max() * 1.01],
                colors=[mpl.colors.to_rgba(DEG_COL[k], 0.16), mpl.colors.to_rgba(DEG_COL[k], 0.42)], zorder=2)
    ax.contour(cx, cy, H, levels=[l90, l50], colors=[DEG_COL[k]], linewidths=[0.5, 0.8], zorder=3)
LABPOS = {1: (-6, 9, "right"), 2: (9, 8, "left"), 3: (-4, -12, "center")}
for k in [1, 2, 3]:
    h = p5[p5["degurba"] == k]
    mx = np.exp(np.average(np.log(h["rx"]), weights=h["pop"]))
    my = np.exp(np.average(np.log(h["ry"]), weights=h["pop"]))
    ax.scatter(mx, my, s=42, color=DEG_COL[k], edgecolor="white", lw=1.0, zorder=7, marker=MK[k])
    dx, dy, ha = LABPOS[k]
    ax.annotate(DEG_LAB[k], xy=(mx, my), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha,
                color=DEG_COL[k], fontweight="bold", zorder=8, path_effects=HALO)
CITY_OFF = {"DK": (-4, 12), "NL": (16, 12), "CH": (-18, -11), "UK": (-12, -13), "FR": (4, 12)}
for c in PRIV5:
    g = p5[p5["cntr_code"] == c]
    big = g.loc[g["pop"].idxmax()]
    ax.plot(big["rx"], big["ry"], "o", ms=2.6, mfc="white", mec=INK, mew=0.6, zorder=8)
    ax.annotate(NM.get(big["unit"], ""), xy=(big["rx"], big["ry"]), xytext=CITY_OFF[c], textcoords="offset points", fontsize=7,
                color=INK, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.35, shrinkA=1, shrinkB=2),
                zorder=8, path_effects=HALO)
ax.text(0.27, 1 / 0.27 * 1.07, "national per-resident savings", fontsize=7, color=INK, ha="left", va="bottom", rotation=-38.5, rotation_mode="anchor")
ax.text(0.5, 2 / 0.5 * 1.07, "twice national", fontsize=7, color=INK, ha="left", va="bottom", rotation=-38.5, rotation_mode="anchor")
ax.text(1.3, 0.5 / 1.3 * 0.93, "half national", fontsize=7, color=INK, ha="left", va="top", rotation=-38.5, rotation_mode="anchor")
tl = p5[(p5["rx"] < 1) & (p5["ry"] > 1)]
P = p5["pop"].sum()
ax.text(0.965, 0.965, "Fewer cars, higher electric share", transform=ax.transAxes, va="top", ha="right", fontsize=7, color=INK, fontweight="bold")
ax.text(0.965, 0.925, f"{tl['pop'].sum() / P * 100:.0f}% of residents, "
        f"{tl.loc[tl['degurba'] == 1, 'pop'].sum() / tl['pop'].sum() * 100:.0f}% of them in cities",
        transform=ax.transAxes, va="top", ha="right", fontsize=7, color=INK)
ax.text(0.035, 0.035, "Shading holds 50% and 90%\nof the residents of each class", transform=ax.transAxes, ha="left", fontsize=7, color=INK)
ax.axvline(1, color=LIGHT, lw=0.5, zorder=1)
ax.axhline(1, color=LIGHT, lw=0.5, zorder=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(*XL)
ax.set_ylim(*YL)
logfmt(ax)
ax.set_xticks([0.25, 0.5, 1, 2])
ax.set_yticks([0.25, 0.5, 1, 2, 4])
ax.set_xlabel("Private cars per resident, relative to national")
ax.set_ylabel("Electric share of private cars, relative to national")
letter(ax, "a", x=-0.08, y=1.0)

# b: ridgeline of per-resident savings by class
ax = fig.add_subplot(gs[0, 1])
grid = np.linspace(np.log10(0.1), np.log10(5), 300)
dens = {k: wkde(np.log10(p5.loc[p5["degurba"] == k, "rk"]), p5.loc[p5["degurba"] == k, "pop"], grid, 0.05) for k in [1, 2, 3]}
top = max(d.max() for d in dens.values())
for i, k in enumerate([1, 2, 3]):
    base = (2 - i) * 0.8
    dd = dens[k] / top
    h = p5[p5["degurba"] == k]
    med = wq(h["rk"], h["pop"], 0.5)
    ax.fill_between(10 ** grid, base, base + dd, color=DEG_COL[k], alpha=0.8, lw=0, zorder=3 + i)
    ax.plot(10 ** grid, base + dd, color="white", lw=0.8, zorder=3 + i)
    ax.plot([0.12, 4], [base, base], color=DEG_COL[k], lw=0.5, zorder=3 + i)
    ax.plot([med, med], [base, base + np.interp(np.log10(med), grid, dd)], color="white", lw=0.9, zorder=4 + i)
    ax.text(0.125, base + 0.07, DEG_LAB[k], fontsize=7, color=DEG_COL[k], fontweight="bold", va="bottom", zorder=9)
    ax.text(3.9, base + 0.14, f"median {med:.2f}", fontsize=7, color=INK, va="bottom", ha="right", zorder=9)
ax.axvline(1, color=INK2, lw=0.5, ls=(0, (2, 2)), zorder=10)
ax.set_xscale("log")
ax.set_xlim(0.12, 4)
ax.set_ylim(0, 2.7)
logfmt(ax, "x")
ax.set_xticks([0.25, 0.5, 1, 2, 4])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Per-resident savings, relative to national")
letter(ax, "b", x=0.0, y=1.0)

# c, d: decomposition of the city/rural ratio and the mileage premium needed for parity
sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.12, width_ratios=[1.15, 1])
ordc = summ_p.loc[PRIV5, "kgcap_ratio_city_rural"].sort_values(ascending=False).index.tolist()
ax = fig.add_subplot(sub[0])
for i, c in enumerate(ordc):
    cars = summ_p.at[c, "carcap_city"] / summ_p.at[c, "carcap_rural"]
    net = summ_p.at[c, "kgcap_ratio_city_rural"]
    ax.annotate("", xy=(cars, i - 0.17), xytext=(1, i - 0.17), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=5))
    ax.annotate("", xy=(net, i + 0.17), xytext=(cars, i + 0.17), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=5))
    ax.plot([cars, cars], [i - 0.17, i + 0.17], color=MUTED, lw=0.4)
    ax.text(max(net, cars) * 1.03, i + 0.17, f"{net:.2f}", fontsize=7, color=INK, va="center", fontweight="bold")
ax.axvline(1, color=INK2, lw=0.5)
ax.set_xscale("log")
ax.set_xlim(0.53, 1.12)
ax.set_ylim(len(ordc) - 0.45, -1.35)
logfmt(ax, "x")
ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1])
ax.set_yticks(range(len(ordc)))
ax.set_yticklabels([NAMES[c] for c in ordc])
ax.tick_params(axis="y", length=0)
ax.text(0.54, -1.12, "fewer cars per resident", fontsize=7, color=BLUE, fontweight="bold", va="center")
ax.text(0.54, -0.72, "higher electric share", fontsize=7, color=ORANGE, fontweight="bold", va="center")
ax.set_xlabel("Per-resident savings,\ncities / rural areas")
letter(ax, "c", x=-0.42, y=1.0)

ax = fig.add_subplot(sub[1])
obs_m = pd.read_csv(TAB / "mileage_by_degurba_observed.csv")
uk = pd.read_csv(TAB / "uk_mot_mileage_by_degurba.csv")
ukb = uk[(uk["fuel"] == "BEV") & (uk["age_band"] == "3-4")].iloc[0]
w_ = obs_m.pivot(index="country", columns="class", values="km_all")
wb = obs_m.pivot(index="country", columns="class", values="km_bev")
pts = {"UK": (ukb["city"] / ukb["rural"] - 1) * 100, "NL": (w_.at["NL", "city"] / w_.at["NL", "rural"] - 1) * 100,
       "NO": (wb.at["NO", "city"] / wb.at["NO", "rural"] - 1) * 100}
lo, hi = min(pts.values()), max(pts.values())
ax.axvspan(lo, hi, color=LIGHT, alpha=0.7, lw=0, zorder=0)
for i, c in enumerate(ordc):
    be = (1 / summ_p.at[c, "kgcap_ratio_city_rural"] - 1) * 100
    ax.plot([0, be], [i, i], color=INK2, lw=0.8, solid_capstyle="butt", zorder=2)
    ax.plot(be, i, "o", ms=4, color=INK, mec="white", mew=0.5, zorder=3)
    ax.text(be + 2.5, i, f"+{be:.0f}%", fontsize=7, color=INK, va="center", fontweight="bold")
ax.axvline(0, color=INK2, lw=0.5)
ax.text(hi + 2, -0.92, "observed difference\n(UK, NL, NO)", fontsize=7, color=INK, va="center", ha="left")
ax.set_xlim(-12, 62)
ax.set_ylim(len(ordc) - 0.45, -1.35)
ax.set_xticks([0, 20, 40, 60])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("City mileage premium\nneeded for parity (%)")
letter(ax, "d", x=0.02, y=1.0)
save(fig, "Fig3_v2")

# ================================================================== Fig 4
fig = plt.figure(figsize=(183 * MM, 122 * MM))
gs = GridSpec(2, 2, width_ratios=[1, 1.32], height_ratios=[1, 1], wspace=0.34, hspace=0.42, left=0.065, right=0.985, top=0.93, bottom=0.085)

# a: income gradient
ax = fig.add_subplot(gs[0, 0])
inc = u_prv[u_prv["income"].notna() & (u_prv["cars"] > 0)].copy()
inc["pct"] = inc.groupby("cntr_code")["income"].rank(pct=True) * 100
bins = np.linspace(0, 100, 11)
curves = {}
for c, g in inc.groupby("cntr_code"):
    g = g.assign(b=pd.cut(g["pct"], bins, labels=False, include_lowest=True))
    s = g.groupby("b").apply(lambda h: h["EV"].sum() / h["cars"].sum(), include_groups=False) / (g["EV"].sum() / g["cars"].sum())
    curves[c] = s.reindex(range(10)).values
dec = np.arange(1, 11)
M = pd.DataFrame(curves, index=dec)
for c in M.columns:
    ax.plot(dec, M[c], color=LIGHT, lw=0.6, zorder=2)
med = M.median(axis=1)
q1, q3 = M.quantile(0.25, axis=1), M.quantile(0.75, axis=1)
ax.fill_between(dec, q1, q3, color=BLUE, alpha=0.2, lw=0, zorder=3)
ax.plot(dec, med, color=BLUE, lw=1.6, zorder=4, solid_capstyle="round")
ax.plot([1, 10], [med.iloc[0], med.iloc[-1]], "o", ms=3.6, color=BLUE, mec="white", mew=0.6, zorder=5)
ax.axhline(1, color=INK2, lw=0.5, ls=(0, (2, 2)), zorder=1)
ax.annotate(f"{med.iloc[-1] / med.iloc[0]:.1f}× the\npoorest decile", xy=(10, med.iloc[-1]), xytext=(-6, 13), textcoords="offset points",
            fontsize=7, color=BLUE, ha="right", va="bottom", fontweight="bold")
ax.text(0.8, 2.9, f"Median of {M.shape[1]} countries\nand interquartile range", fontsize=7, color=BLUE, va="top")
ax.text(10.2, 0.3, "Grey lines, individual countries", fontsize=7, color=INK, ha="right", va="center")
ax.set_yscale("log")
ax.set_ylim(0.15, 3.2)
logfmt(ax, "y")
ax.set_yticks([0.25, 0.5, 1, 2])
ax.set_xlim(0.6, 10.4)
ax.set_xticks(dec)
ax.set_xlabel("Municipal income decile within country")
ax.set_ylabel("Electric share relative to national")
letter(ax, "a", x=-0.13, y=1.0)

# b: city/rural ratio against national adoption
ax = fig.add_subplot(gs[1, 0])
ts = pd.read_csv(TAB / "degurba_ts.csv")
o4 = pd.read_csv(ROOT / "data/external/obs_fleet_4c.csv")
natp = (o4.groupby(["cntr_code", "year"])[["EV_priv", "cars_priv"]].sum().pipe(lambda d: d["EV_priv"] / d["cars_priv"] * 100)).rename("nat").reset_index()
nn = pd.read_csv(ROOT / "data/nordic_lau_observed.csv")
nn["EV"] = nn["BEV_obs"] + nn["PHEV_obs"].fillna(0)
nata = (nn.groupby(["cntr_code", "year"])[["EV", "cars_obs"]].sum().pipe(lambda d: d["EV"] / d["cars_obs"] * 100)).rename("nat").reset_index()
L4 = [("DK", "private", BLUE, (4, 5, "left")), ("FR", "private", MAGENTA, (4, -6, "left")), ("CH", "private", AQUA, (5, 2, "left")),
      ("UK", "private", YELLOW, (-3, 7, "right")), ("SE", "all", MUTED, (-5, -7, "right")), ("NO", "all", INK2, (5, 0, "left"))]
for c, scope, col, (dx, dy, ha) in L4:
    src = natp if scope == "private" else nata
    t = ts[(ts["country"] == c) & (ts["scope"] == scope)].merge(src[src["cntr_code"] == c], on="year").sort_values("year")
    t = t[t["nat"] > 0]
    ls = "-" if scope == "private" else (0, (3, 1.5))
    ax.plot(t["nat"], t["ratio_city_rural"], color=col, lw=1.1, ls=ls, zorder=3)
    ax.plot(t["nat"].iloc[0], t["ratio_city_rural"].iloc[0], "o", ms=2.6, mfc="white", mec=col, mew=0.7, zorder=4)
    ax.plot(t["nat"].iloc[-1], t["ratio_city_rural"].iloc[-1], "o", ms=3, color=col, mec="white", mew=0.4, zorder=4)
    ax.annotate(f"{NAMES[c]} {int(t['year'].iloc[0])}–{str(int(t['year'].iloc[-1]))[2:]}", xy=(t["nat"].iloc[-1], t["ratio_city_rural"].iloc[-1]),
                xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK if col in (MUTED, INK2) else col, fontweight="bold", ha=ha, va="center", path_effects=HALO)
ax.axhline(1, color=INK2, lw=0.5, ls=(0, (2, 2)), zorder=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.12, 75)
ax.set_ylim(0.85, 7)
logfmt(ax)
ax.set_xticks([0.2, 1, 5, 20])
ax.set_yticks([1, 2, 4])
ax.set_xlabel("National electric share of cars (%)")
ax.set_ylabel("Electric share, cities / rural areas")
ax.text(0.97, 0.95, "solid, private keepers\ndashed, all keepers", transform=ax.transAxes, fontsize=7, color=INK, ha="right", va="top")
letter(ax, "b", x=-0.13, y=1.0)

# c: forest plot of standardized coefficients, grouped by whether company cars can be excluded
reg = pd.read_csv(TAB / "cross_section_regressions_private.csv")
vars4 = [("ln income (official)", "Income", BLUE), ("ln density", "Population\ndensity", ORANGE),
         ("ln(1+chargers/1k cars)", "Chargers\nper car", AQUA), ("HDD (1,000)", "Heating\ndegree days", YELLOW)]
binc = reg[reg["var"] == "ln income (official)"].set_index("country")["beta_std"]
g_priv = sorted(PRIV5, key=lambda c: -binc[c])
g_all = sorted([c for c in NAMES if c not in PRIV5], key=lambda c: -binc[c])
ypos = {c: i for i, c in enumerate(g_priv)} | {c: i + len(g_priv) + 1.5 for i, c in enumerate(g_all)}
r2 = reg.groupby("country")["r2"].first()
sub = GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[:, 1], wspace=0.1, width_ratios=[1, 1, 1, 1, 0.34])
YLIM = (max(ypos.values()) + 0.6, -1.15)
for j, (key, lab, col) in enumerate(vars4):
    ax = fig.add_subplot(sub[j])
    ax.patch.set_alpha(0)
    r = reg[reg["var"] == key].set_index("country")
    for c, y in ypos.items():
        ax.axhline(y, color=GRID, lw=0.4, zorder=0)
        b, se = r.at[c, "beta_std"], r.at[c, "se"]
        ax.plot([b - 1.96 * se, b + 1.96 * se], [y, y], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
        if c in PRIV5:
            ax.plot(b, y, "o", ms=3.8, color=col, mec="white", mew=0.5, zorder=3)
        else:
            ax.plot(b, y, "o", ms=3.4, mfc="white", mec=col, mew=0.9, zorder=3)
    ax.axvline(0, color=INK2, lw=0.5, zorder=1)
    ax.set_xlim(-0.35, 1.02)
    ax.set_ylim(*YLIM)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_title(lab, fontsize=7, color=INK, pad=3, fontweight="bold", linespacing=1.0)
    if j == 0:
        ax.set_yticks(list(ypos.values()))
        ax.set_yticklabels([NAMES[c] for c in ypos])
        ax.tick_params(axis="y", length=0)
        ax.text(-0.06, -0.75, "Private keepers", transform=ax.get_yaxis_transform(), fontsize=7, color=INK,
                fontweight="bold", va="center", ha="right")
        ax.text(-0.06, len(g_priv) + 0.6, "All keepers\n(company cars included)", transform=ax.get_yaxis_transform(), fontsize=7,
                color=INK, fontweight="bold", va="center", ha="right", linespacing=1.0)
        letter(ax, "c", x=-0.62, y=1.0)
    else:
        ax.set_yticks([])
    ax.spines["left"].set_visible(False)
ax = fig.add_subplot(sub[4])
for c, y in ypos.items():
    ax.text(0.5, y, f"{r2[c]:.2f}", fontsize=7, color=INK, ha="center", va="center")
ax.set_ylim(*YLIM)
ax.set_xlim(0, 1)
ax.set_title("R²", fontsize=7, color=INK, pad=3, fontweight="bold")
ax.set_axis_off()
fig.text(0.72, 0.028, "Standardized coefficient (95% confidence interval)", ha="center", fontsize=7, color=INK)
save(fig, "Fig4_v2")
print("saved", sorted(p.name for p in OUT.glob("*_v2.png")))
