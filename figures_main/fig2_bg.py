#!/usr/bin/env python
"""Main-text Figure 2, panels b-g, combined 3x2 figure (row = MSA, col = outcome):

  row 1: Philadelphia (COVID-19)    b Segregation increase | c Mobility reduction
  row 2: Los Angeles (CA Wildfire)  d | e
  row 3: Miami (Hurricane Eta)      f | g

Each subplot is exactly 2:1. Point size uses the original per-pipeline formulas;
annotations: "rho = -0.xxxx" upper right, "y = kx + b" on the fitted line. The
fitted line is the paper's bootstrap fit (mean of 10 OLS fits on 90% venue
subsamples per sector, 95% CI = 1.96*SE); its parameters are shipped in
data/fig_data/fig2_fitlines.csv. Spearman rho is recomputed here from the
sector-level table.

Data: data/fig_data/fig2_panels_sector.csv, data/fig_data/fig2_fitlines.csv
Output: output/Fig2_combined_b-g.pdf
Run from the package root:  python3 figures_main/fig2_bg.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)
import font_utils  # noqa: E402

FIG_DATA = os.path.join(PKG, "data", "fig_data")
OUT = os.path.join(PKG, "output")
GILL_FAMILY = font_utils.GILL_FAMILY  # None -> matplotlib default font

UM = "\u2212"
ROWS = [  # (row label, kind, seg panel stem, mob panel stem)
    ("Philadelphia (COVID-19)", "covid",
     "Fig2b_COVID_Philadelphia_seg", "Fig2c_COVID_Philadelphia_mob"),
    ("Los Angeles (CA Wildfire)", "dis",
     "Fig2d_CAWildfire_LosAngeles_seg", "Fig2e_CAWildfire_LosAngeles_mob"),
    ("Miami (Hurricane Eta)", "dis",
     "Fig2f_HurricaneEta_Miami_seg", "Fig2g_HurricaneEta_Miami_mob"),
]


def node_sizes(sec, kind):
    # ORIGINAL node-size formulas (the two original pipelines differ):
    if kind == "covid":
        return [int(np.power(v, 1 / 1.5) * 0.1) for v in sec["visits"]]
    return [int(np.power(v, 1 / 2.5) * 10) for v in sec["visits"]]


def draw(ax, sec, fit, var, kind, size_scale=1.0):
    ycol = "seg_increase" if var == "seg" else "mob_reduction"
    x = sec["centrality"].to_numpy()
    y = sec[ycol].to_numpy()
    sizes = [max(1, int(sz * size_scale)) for sz in node_sizes(sec, kind)]
    ax.scatter(x, y, s=sizes, edgecolor="slategray", c="lightgray", zorder=2)
    mean_k, mean_b, se_k, se_b = fit
    xseq = np.linspace(np.min(x), np.max(x), 100)
    ax.plot(xseq, mean_b + mean_k * xseq, c="firebrick", linestyle="--", linewidth=4)
    ax.fill_between(xseq, (mean_b - 1.96 * se_b) + (mean_k - 1.96 * se_k) * xseq,
                    (mean_b + 1.96 * se_b) + (mean_k + 1.96 * se_k) * xseq,
                    color="firebrick", alpha=0.2, zorder=1)
    r = spearmanr(x, y)
    rho_txt = f"\u03c1 = {UM}{abs(r.statistic):.4f}" if r.statistic < 0 else f"\u03c1 = {r.statistic:.4f}"
    ax.text(0.97, 0.95, rho_txt, transform=ax.transAxes, ha="right", va="top", fontsize=34)
    # equation below the CI band (outside the red region), kept inside y-limits
    xm = np.min(x) + 0.35 * (np.max(x) - np.min(x))
    band_lo = (mean_b - 1.96 * se_b) + (mean_k - 1.96 * se_k) * xm
    y_span = np.max(y) - np.min(y)
    y_eq = max(band_lo - 0.09 * y_span, np.min(y) + 0.05 * y_span)
    ktxt = f"{UM}{abs(mean_k):.2f}" if mean_k < 0 else f"{mean_k:.2f}"
    btxt = f"+ {abs(mean_b):.2f}" if mean_b >= 0 else f"{UM} {abs(mean_b):.2f}"
    ax.text(xm, y_eq, f"y = {ktxt}x {btxt}", fontsize=30, color="black")
    ax.set_xlabel("Centrality", fontsize=42, fontfamily=GILL_FAMILY)
    ax.set_ylabel("Segregation increase" if var == "seg" else "Mobility reduction",
                  fontsize=42, fontfamily=GILL_FAMILY)
    ax.tick_params(labelsize=30)
    ax.set_box_aspect(0.5)


def main():
    sec_df = pd.read_csv(os.path.join(FIG_DATA, "fig2_panels_sector.csv"))
    fits = pd.read_csv(os.path.join(FIG_DATA, "fig2_fitlines.csv")).set_index("panel")

    # size_scale keeps the RELATIVE point size of the original 30x15 panels:
    # point area s (pt^2) is absolute, so on the combined grid's narrower axes
    # the same s looks bigger; scale s by (w_axes/30)^2.
    fig0, ax0 = plt.subplots(figsize=(32, 26))
    fig0.tight_layout()
    fig0.canvas.draw()
    w_axes = ax0.get_window_extent().transformed(fig0.dpi_scale_trans.inverted()).width / 2
    plt.close(fig0)
    size_scale = (w_axes / 30) ** 2
    print(f"axes width {w_axes:.1f} in -> size_scale {size_scale:.3f}")

    fig, axes = plt.subplots(3, 2, figsize=(32, 26))
    for i, (label, kind, stem_seg, stem_mob) in enumerate(ROWS):
        sec = sec_df[sec_df["panel"] == stem_seg].reset_index(drop=True)
        for j, (var, stem) in enumerate([("seg", stem_seg), ("mob", stem_mob)]):
            f = fits.loc[stem]
            draw(axes[i, j], sec, (f["mean_k"], f["mean_b"], f["se_k"], f["se_b"]),
                 var, kind, size_scale)
        axes[i, 0].annotate(label, xy=(-0.14, 0.5), xycoords="axes fraction",
                            fontsize=34, rotation=90, va="center", ha="center",
                            fontfamily=GILL_FAMILY)
        print(f"{label:<30} seg rho={spearmanr(sec['centrality'], sec['seg_increase']).statistic:+.4f}  "
              f"mob rho={spearmanr(sec['centrality'], sec['mob_reduction']).statistic:+.4f}",
              flush=True)

    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "Fig2_combined_b-g.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {OUT}/Fig2_combined_b-g.pdf")


if __name__ == "__main__":
    main()
