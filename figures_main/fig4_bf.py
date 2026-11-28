#!/usr/bin/env python
"""Main-text Figure 4, panels b-f: spatial and accessibility characteristics
of core vs peripheral venues across the 16 unique MSAs.

Metrics (per MSA, mean over the group's venues): radius of gyration, minimum
enclosing radius, entropy of the visit distribution, 15-minute-walk population
access, distance to transit. For MSAs studied under two shocks the two values
are averaged, giving 16 unique MSAs. Statistics printed: two-sided Wilcoxon
signed-rank on core-minus-peripheral differences (approximate and exact).

Data: data/fig_data/fig4bf_5metrics.csv
Output: output/fig4bde_5panels_16msa_3x2.pdf
Run from the package root:  python3 figures_main/fig4_bf.py
"""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fig4_common import CORE_X, PERI_X, OUTDIR, wilcoxon_exact_and_approx

DETAIL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "data", "fig_data", "fig4bf_5metrics.csv")

METRICS = [  # (column stub, ylabel) — diff = core - peri
    ("rog_km", "Radius of Gyration (km)"),
    ("mer_deg", "Minimum Enclosing Radius (deg)"),
    ("entropy", "Entropy"),
    ("walk_pop_access", "Walkable population (15-min)"),
    ("transit_dist_m", "Distance to transit (m)"),
]
# network-MSA label -> unique MSA key (Miami/LA merge their two networks)
DUP = {"Miami": "Miami", "33100": "Miami",
       "LosAngeles": "Los Angeles", "31080": "Los Angeles"}


def unique_key(shock, msa):
    return DUP.get(msa, msa)


def assemble16(df):
    """16 unique MSAs; dup MSAs average core/peri values across their networks."""
    rows = []
    for key, g in df.groupby(df.apply(lambda r: unique_key(r["shock"], r["msa"]), axis=1)):
        row = {"msa": key, "n_networks": len(g)}
        for stub, _ in METRICS:
            row[f"core_{stub}"] = float(g[f"core_{stub}"].mean())
            row[f"peri_{stub}"] = float(g[f"peri_{stub}"].mean())
            row[f"diff_{stub}"] = row[f"core_{stub}"] - row[f"peri_{stub}"]
        rows.append(row)
    return pd.DataFrame(rows)


def draw_panel(ax, core, peri, ylabel, ytick_size=9, group_label_size=12):
    meds = (core.median(), peri.median())
    # bubbles behind the dots, at the column medians
    ax.scatter([CORE_X], [meds[0]], s=5200, color="lightcoral", alpha=0.28,
               edgecolors="none", zorder=1)
    ax.scatter([PERI_X], [meds[1]], s=5200, color="cornflowerblue", alpha=0.25,
               edgecolors="none", zorder=1)
    # per-MSA dots
    ax.scatter([CORE_X] * len(core), core, s=28, color="firebrick", alpha=0.5,
               edgecolors="none", zorder=2)
    ax.scatter([PERI_X] * len(peri), peri, s=28, color="cornflowerblue", alpha=0.4,
               edgecolors="none", zorder=2)
    # median triangles
    ax.scatter([CORE_X], [meds[0]], marker="^", s=70, color="indianred",
               edgecolors="none", zorder=3)
    ax.scatter([PERI_X], [meds[1]], marker="^", s=70, color="#2B4C9B",
               edgecolors="none", zorder=3)
    # axes
    ax.set_xlim(0.15, 1.35)
    lo = min(core.min(), peri.min())
    hi = max(core.max(), peri.max())
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    ax.set_xticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
    ax.tick_params(axis="y", labelsize=ytick_size)
    ax.text(CORE_X, -0.075, "Core", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=group_label_size, color="firebrick")
    ax.text(PERI_X, -0.075, "Peripheral", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=group_label_size, color="cornflowerblue")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(DETAIL)
    u16 = assemble16(df)
    assert len(u16) == 16, len(u16)

    # ---- Wilcoxon on the 16 points per metric ----
    recs = []
    print("===== Wilcoxon signed-rank, 16 unique MSAs (core - peri) =====")
    for stub, label in METRICS:
        diffs = u16[f"diff_{stub}"].values
        p_a, p_e, r, n = wilcoxon_exact_and_approx(diffs)
        cm, pm = u16[f"core_{stub}"].median(), u16[f"peri_{stub}"].median()
        recs.append(dict(metric=stub, n_msa=n, core_median=round(cm, 3),
                         peri_median=round(pm, 3), wilcoxon_p=round(p_a, 4),
                         exact_p=round(p_e, 4), effect_r=round(r, 3),
                         core_gt_peri=int((diffs > 0).sum()),
                         core_lt_peri=int((diffs < 0).sum())))
        print(f"  {label:<32} core={cm:>10.2f} peri={pm:>10.2f} p={p_a:.4f} "
              f"r={r:.2f} n={n} (+{int((diffs > 0).sum())}/-{int((diffs < 0).sum())})")
    summ = pd.DataFrame(recs)
    summ.to_csv(os.path.join(OUTDIR, "fig4bf_16msa_wilcoxon.csv"), index=False)

    # ---- main-text figure: 5 panels, 16 MSAs, landscape 3+2 (no letters) ----
    # 6-column gridspec: top row 3 panels span 2 cols each; bottom 2 panels centered
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 6)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])]
    for ax, (stub, label) in zip(axes, METRICS):
        draw_panel(ax, u16[f"core_{stub}"], u16[f"peri_{stub}"], label,
                   ytick_size=12, group_label_size=15)
    fig.tight_layout()
    out = os.path.join(OUTDIR, "fig4bde_5panels_16msa_3x2")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out}.pdf")


if __name__ == "__main__":
    main()
