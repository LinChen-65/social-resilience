#!/usr/bin/env python
"""Supplementary Figures 5-6: sector centrality vs outcomes, per disaster MSA.

One figure per disaster; one row per MSA (left: segregation increase, right:
mobility reduction). Fitted lines are the paper's bootstrap fits (parameters
shipped in data/fig_data/si56_fitlines.csv); Spearman correlations are
recomputed here from the sector-level table and annotated per panel.

  SI Fig 5  output/SI56_HurricaneEta.pdf   (Miami, Tampa, Cape Coral, Sarasota)
  SI Fig 6  output/SI56_CAWildfire.pdf     (Los Angeles, Oxnard, San Francisco, Sacramento)

Data: data/fig_data/si56_sector.csv, data/fig_data/si56_fitlines.csv
Run from the package root:  python3 figures_si/si_fig5_6.py
"""
import os
import string

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DATA = os.path.join(PKG, "data", "fig_data")
OUTDIR = os.path.join(PKG, "output")
LETTERS = string.ascii_lowercase


def draw_panel(ax, sec, fit, var, ylabel, letter):
    """Same data and the paper's fitting procedure as the main-text Fig 2 panels."""
    ycol = "seg_increase" if var == "seg" else "mob_reduction"
    x = sec["centrality"].to_numpy()
    y = sec[ycol].to_numpy()
    k, b, se_k, se_b = fit
    ax.scatter(x, y, s=60, c="slategray", alpha=0.55, edgecolor="k",
               linewidth=0.8, zorder=2)
    xseq = np.linspace(np.min(x), np.max(x), 100)
    ax.plot(xseq, b + k * xseq, c="darkred", ls="--", lw=2.5)
    ax.fill_between(xseq, (b - 1.96 * se_b) + (k - 1.96 * se_k) * xseq,
                    (b + 1.96 * se_b) + (k + 1.96 * se_k) * xseq,
                    color="firebrick", alpha=0.15, zorder=1)
    r = spearmanr(x, y)
    ax.text(0.97, 0.95, f"Spearman corr.={r.statistic:.3f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=17,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.85))
    xm = np.min(x) + 0.6 * (np.max(x) - np.min(x))
    ax.text(xm, b + k * xm + 0.04 * (np.max(y) - np.min(y)),
            f"y = {k:.3f}x {'+' if b >= 0 else '-'} {abs(b):.3f}",
            fontsize=14, color="darkred", ha="center")
    ax.set_xlabel("Centrality", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.tick_params(labelsize=14)
    ax.set_box_aspect(0.5)  # exact 2:1 (h/w)
    ax.set_title(f"{letter}", fontsize=20, fontweight="bold", loc="left")
    return dict(rho=round(float(r.statistic), 4), p=float(f"{r.pvalue:.3g}"), n=len(x))


def combined_figure(stem, cities):
    """cities: list of (city_label, sec, fits). One row per city: seg | mob."""
    n = len(cities)
    fig, axes = plt.subplots(n, 2, figsize=(22, 6.2 * n))
    if n == 1:
        axes = np.array([axes])
    rows = []
    for i, (label, sec, fits) in enumerate(cities):
        rs = draw_panel(axes[i, 0], sec, fits["seg"], "seg", "Segregation increase",
                        LETTERS[2 * i])
        rm = draw_panel(axes[i, 1], sec, fits["mob"], "mob", "Mobility reduction",
                        LETTERS[2 * i + 1])
        axes[i, 0].annotate(label, xy=(-0.14, 0.5), xycoords="axes fraction",
                            fontsize=20, rotation=90, va="center", ha="center")
        rows += [dict(city=label, measure="seg_increase", **rs),
                 dict(city=label, measure="mob_reduction", **rm)]
        print(f"{label:<24} seg rho={rs['rho']:+.3f}   mob rho={rm['rho']:+.3f}", flush=True)
    fig.tight_layout(rect=[0.02, 0, 1, 0.97])
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(os.path.join(OUTDIR, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    return rows


def main():
    sec_df = pd.read_csv(os.path.join(FIG_DATA, "si56_sector.csv"))
    fit_df = pd.read_csv(os.path.join(FIG_DATA, "si56_fitlines.csv"))
    all_rows = []
    for shock, stem in (("HurricaneEta", "SI56_HurricaneEta"),
                        ("CAWildfire", "SI56_CAWildfire")):
        cities = []
        for name, g in sec_df[sec_df["shock"] == shock].groupby("city", sort=False):
            fits = {}
            for var in ("seg", "mob"):
                f = fit_df[(fit_df["shock"] == shock) & (fit_df["city"] == name) &
                           (fit_df["var"] == var)].iloc[0]
                fits[var] = (f["mean_k"], f["mean_b"], f["se_k"], f["se_b"])
            cities.append((name, g.reset_index(drop=True), fits))
        all_rows += combined_figure(stem, cities)
    out = os.path.join(OUTDIR, "si_fig56_segmob_correlations.csv")
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print(f"\nsaved {len(all_rows)} rows -> {out}")


if __name__ == "__main__":
    main()
