"""Supplementary Figs 1-4 and Extended Data Figs 4-5. Inputs: paper/tables/*.csv. Outputs: paper/figures/"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "paper/tables"
OUT = ROOT / "paper/figures"
MM = 1 / 25.4

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2b62a3", "#e0674a", "#1d9a80", "#d4961e", "#9a5fa8"
INK, INK2, MUTED, GRID = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#ebebeb"
NAMES = {"SE": "Sweden", "NO": "Norway", "DK": "Denmark", "FI": "Finland", "NL": "Netherlands", "CH": "Switzerland",
         "DE": "Germany", "UK": "United Kingdom", "FR": "France", "IT": "Italy", "ES": "Spain"}
C11 = ["SE", "NO", "DK", "FI", "NL", "CH", "DE", "UK", "FR", "IT", "ES"]
PRIV5 = ["DK", "NL", "CH", "UK", "FR"]
VARS = [("ln income (official)", "Income", BLUE), ("ln density", "Population density", ORANGE),
        ("ln(1+chargers/1k cars)", "Chargers per car", AQUA), ("HDD (1,000)", "Heating degree days", YELLOW)]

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
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


def xgrid(ax):
    ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ S1 company cars and coefficients
ra = pd.read_csv(TAB / "cross_section_regressions.csv")
rp = pd.read_csv(TAB / "cross_section_regressions_private.csv")
fig, axes = plt.subplots(1, 2, figsize=(120 * MM, 48 * MM), sharey=True)
for ax, (v, lab, col), let in zip(axes, VARS[1::-1], ["a", "b"]):
    for i, c in enumerate(PRIV5[::-1]):
        a = ra[(ra["country"] == c) & (ra["var"] == v)].iloc[0]
        p = rp[(rp["country"] == c) & (rp["var"] == v)].iloc[0]
        ax.annotate("", xy=(p["beta_std"], i), xytext=(a["beta_std"], i),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7, shrinkA=3, shrinkB=3, mutation_scale=5))
        ax.plot(a["beta_std"], i, "o", ms=4.5, mfc="white", mec=col, mew=1.0, zorder=3)
        ax.plot(p["beta_std"], i, "o", ms=4.5, color=col, mec="white", mew=0.5, zorder=4)
    ax.axvline(0, color=INK2, lw=0.5)
    ax.set_yticks(range(len(PRIV5)))
    ax.set_yticklabels([NAMES[c] for c in PRIV5[::-1]])
    ax.set_xlabel(f"Standardized coefficient, {lab.lower()}")
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(-0.6, len(PRIV5) - 0.4)
    xgrid(ax)
    letter(ax, let)
h = [Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=INK2, label="All keepers"),
     Line2D([], [], marker="o", ls="", ms=4.5, color=INK2, label="Private keepers")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, 0.97), ncol=2)
fig.tight_layout(w_pad=1.5)
save(fig, "FigS1")

# ------------------------------------------------------------------ S2 Shapley
s = pd.read_csv(TAB / "cross_section_shapley_private.csv").set_index("var")
order = s.sum().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(110 * MM, 62 * MM))
left = np.zeros(len(order))
for v, lab, col in VARS:
    vals = s.loc[v, order].to_numpy()
    ax.barh(range(len(order)), vals, left=left, color=col, height=0.62, edgecolor="white", lw=0.6, label=lab, zorder=3)
    for i, (l, w) in enumerate(zip(left, vals)):
        if w >= 0.09:
            ax.text(l + w / 2, i, f"{w:.2f}", ha="center", va="center", fontsize=7, color="white")
    left += vals
for i, t in enumerate(left):
    ax.text(t + 0.01, i, f"R² {t:.2f}", va="center", fontsize=7, color=INK)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([NAMES[c] + ("" if c in PRIV5 else "*") for c in order])
ax.set_xlim(0, 0.98)
ax.set_xlabel("Contribution to R² (Shapley value)")
xgrid(ax)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=0.9, columnspacing=1.2)
ax.text(0.98, 0.02, "* all keepers (no private/company split)", transform=ax.transAxes, ha="right", fontsize=7, color=INK)
save(fig, "FigS2")

# ------------------------------------------------------------------ S3 DEGURBA vs density quintiles
dg = pd.read_csv(TAB / "degurba_summary_private.csv").set_index("country")
dq = pd.read_csv(TAB / "cross_section_descriptive_private.csv").set_index("country")
fig, axes = plt.subplots(1, 2, figsize=(130 * MM, 58 * MM), sharey=True)
cols = [("EVshare_ratio_city_rural", "EVshare_ratio_Q5_Q1", "EV share"),
        ("kgcap_ratio_city_rural", "kgcap_ratio_Q5_Q1", "Savings per resident")]
ordc = dg.loc[C11, "kgcap_ratio_city_rural"].sort_values().index.tolist()
for ax, (a, b, lab), let in zip(axes, cols, ["a", "b"]):
    for i, c in enumerate(ordc):
        x1, x2 = dg.at[c, a], dq.at[c, b]
        ax.plot([x1, x2], [i, i], color=GRID, lw=2.2, solid_capstyle="round", zorder=1)
        ax.plot(x1, i, "o", ms=4.2, color=BLUE, mec="white", mew=0.5, zorder=3)
        ax.plot(x2, i, "D", ms=3.6, color=ORANGE, mec="white", mew=0.5, zorder=3)
    ax.axvline(1, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.5, 2, 3, 4])
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlim(0.5, 4.5)
    ax.set_xlabel(f"{lab}, urban / rural (log scale)")
    ax.set_yticks(range(len(ordc)))
    ax.set_yticklabels([NAMES[c] + ("" if c in PRIV5 else "*") for c in ordc])
    xgrid(ax)
    letter(ax, let)
h = [Line2D([], [], marker="o", ls="", ms=4.2, color=BLUE, label="Cities / rural areas (DEGURBA)"),
     Line2D([], [], marker="D", ls="", ms=3.6, color=ORANGE, label="Densest / sparsest population quintile")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=2)
axes[1].text(0.98, 0.02, "* all keepers", transform=axes[1].transAxes, ha="right", fontsize=7, color=INK)
fig.tight_layout(w_pad=1.2)
save(fig, "FigS3")

# ------------------------------------------------------------------ ED5 mileage
uk = pd.read_csv(TAB / "uk_mot_mileage_by_degurba.csv")
uk["prem"] = (uk["city"] / uk["rural"] - 1) * 100
obs = pd.read_csv(TAB / "mileage_by_degurba_observed.csv").pivot(index="country", columns="class", values=["km_all", "km_bev"])
fig, axes = plt.subplots(1, 2, figsize=(135 * MM, 55 * MM), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
ages = ["3-4", "5-7", "8-11", "12-19"]
fuels = [("BEV", "Battery-electric", BLUE, "o"), ("hybrid", "Hybrid", MAGENTA, "s"), ("petrol", "Petrol", YELLOW, "^"), ("diesel", "Diesel", MUTED, "D")]
for j, (f, lab, col, mk) in enumerate(fuels):
    g = uk[uk["fuel"] == f].set_index("age_band").loc[ages]
    y = np.arange(len(ages)) + (j - 1.5) * 0.17
    ax.plot(g["prem"], y, mk, ms=3.8, color=col, mec="white", mew=0.4, label=lab, zorder=3)
ax.axvline(0, color=INK2, lw=0.5)
ax.set_yticks(range(len(ages)))
ax.set_yticklabels([f"{a} years" for a in ages])
ax.invert_yaxis()
ax.set_xlabel("City cars' annual mileage vs rural cars (%)")
ax.set_xlim(-6, 54)
ax.set_xticks([0, 10, 20, 30, 40, 50])
xgrid(ax)
ax.legend(loc="lower right", handletextpad=0.3)
ax.set_title("United Kingdom, MOT tests 2023", fontsize=7, color=INK, loc="left")
letter(ax, "a")
ax = axes[1]
rows = [("NL", "km_all", "Netherlands, all cars"), ("NO", "km_all", "Norway, all cars"), ("NO", "km_bev", "Norway, BEV"),
        ("SE (county-level)", "km_all", "Sweden, all cars (county)"), ("SE (county-level)", "km_bev", "Sweden, BEV (county)")]
for i, (c, k, lab) in enumerate(rows):
    v = (obs.at[c, (k, "city")] / obs.at[c, (k, "rural")] - 1) * 100
    col = BLUE if k == "km_bev" else INK2
    ax.barh(i, v, color=col, height=0.55, zorder=3)
    ax.text(v + (0.3 if v >= 0 else -0.3), i, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=7, color=INK)
ax.axvline(0, color=INK2, lw=0.5)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[2] for r in rows])
ax.invert_yaxis()
ax.set_xlim(-16, 16)
ax.set_xlabel("City vs rural annual mileage (%)")
ax.set_title("Municipal statistics", fontsize=7, color=INK, loc="left")
xgrid(ax)
letter(ax, "b")
fig.tight_layout(w_pad=1.5)
save(fig, "EDFig5")

# ------------------------------------------------------------------ ED4 functional urban areas
fz = pd.read_csv(TAB / "fua_size.csv")
fz = fz[(fz["scope"] == "private") & fz["cntr_code"].isin(PRIV5)]
BANDS = [(">= 1 million", "≥1 M"), ("250,000-1 million", "0.25–1 M"), ("< 250,000", "<0.25 M")]
fig, ax = plt.subplots(figsize=(110 * MM, 62 * MM))
COLS5 = {"DK": BLUE, "NL": ORANGE, "CH": AQUA, "UK": YELLOW, "FR": MAGENTA}
MK5 = {"DK": "o", "NL": "s", "CH": "D", "UK": "^", "FR": "v"}
groups = [(f"{b}, core", lab) for b, lab in BANDS] + [(f"{b}, commuting", lab) for b, lab in BANDS] + [("outside FUA", "Outside\nFUAs")]
xpos = [0, 1, 2, 3.4, 4.4, 5.4, 6.8]
for j, c in enumerate(PRIV5):
    g = fz[fz["cntr_code"] == c].set_index("band_cls")["kgcap_rel_national"]
    ys = [g.get(k, np.nan) for k, _ in groups]
    ax.plot(np.array(xpos) + (j - 2) * 0.09, ys, MK5[c], ms=3.8, color=COLS5[c], mec="white", mew=0.4, ls="", label=NAMES[c], zorder=3)
for x0, x1, col, lab in [(-0.4, 2.4, "#e6edf6", "City cores"), (3.0, 5.8, "#fbe7e1", "Commuting zones")]:
    ax.axvspan(x0, x1, color=col, lw=0, zorder=0)
    ax.text((x0 + x1) / 2, 1.53, lab, ha="center", va="top", fontsize=7, color=INK, fontweight="bold")
ax.axhline(1, color=INK2, lw=0.5, ls=(0, (2, 2)))
ax.set_xticks(xpos)
ax.set_xticklabels([lab for _, lab in groups], fontsize=7)
ax.set_xlabel("Population of the functional urban area (millions)")
ax.set_xlim(-0.5, 7.3)
ax.set_ylim(0.6, 1.55)
ax.set_ylabel("Per-resident savings, relative to national")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=5, handletextpad=0.2, columnspacing=1.0)
ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
ax.set_axisbelow(True)
save(fig, "EDFig4")

# ------------------------------------------------------------------ S4 life cycle refinements
av = pd.read_csv(TAB / "lca_annual_variants.csv", index_col=0)
lt = pd.read_csv(TAB / "lca_lifetime_per_bev.csv")
lt = lt[lt["purchase_year"] == 2023].set_index("region").sort_values("lifetime_saving_t_static")
fig, axes = plt.subplots(1, 2, figsize=(150 * MM, 60 * MM), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
lab = {"V2 ICEV real-world +18.1%": "Real-world fuel use of\nconventional cars (+18.1%)",
       "V3 PHEV UF by private/company mix": "Real-world PHEV\nelectric driving",
       "V4 battery by model year": "Battery size and footprint\nby model year",
       "all (V2+V3+V4)": "All three combined"}
keys = list(lab)
vals = av.loc[keys, "2023_vs_base_%"].to_numpy()
y = np.arange(len(keys))
ax.barh(y, vals, color=[BLUE if v > 0 else ORANGE for v in vals], height=0.55, zorder=3)
lo, hi = av.loc["all, low (gap 14%, UF 25%)", "2023_vs_base_%"], av.loc["all, high (gap 21.2%, UF 40%)", "2023_vs_base_%"]
ax.errorbar(vals[-1], y[-1], xerr=[[vals[-1] - lo], [hi - vals[-1]]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=2, zorder=4)
for yi, v in zip(y, vals):
    ax.text(v + 1 if v >= 0 else v, yi - 0.36, f"{v:+.0f}%", va="center", ha="left", fontsize=7, color=INK)
ax.axvline(0, color=INK2, lw=0.5)
ax.set_yticks(y)
ax.set_yticklabels([lab[k] for k in keys])
ax.invert_yaxis()
ax.set_xlim(-22, 32)
ax.set_xlabel("Change in 2023 net savings vs base (%)")
xgrid(ax)
letter(ax, "a")
ax = axes[1]
for i, (r, row) in enumerate(lt.iterrows()):
    ax.plot([row["lifetime_saving_t_static"], row["lifetime_saving_t_dynamic"]], [i, i], color=GRID, lw=2.2, solid_capstyle="round", zorder=1)
    ax.plot(row["lifetime_saving_t_static"], i, "o", ms=4, mfc="white", mec=AQUA, mew=1.0, zorder=3)
    ax.plot(row["lifetime_saving_t_dynamic"], i, "o", ms=4, color=AQUA, mec="white", mew=0.5, zorder=3)
ax.set_yticks(range(len(lt)))
ax.set_yticklabels(lt.index)
ax.set_xlabel("Lifetime net savings of a BEV bought in 2023 (t CO$_2$e)")
ax.set_xlim(12, 42)
xgrid(ax)
h = [Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=AQUA, label="Static grid (2023)"),
     Line2D([], [], marker="o", ls="", ms=4, color=AQUA, label="Dynamic grid (trend)")]
ax.legend(handles=h, loc="upper left")
letter(ax, "b")
fig.tight_layout(w_pad=1.5)
save(fig, "FigS4")
