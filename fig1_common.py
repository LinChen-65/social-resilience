#!/usr/bin/env python
"""Shared plotting code for Figure 1 (panels b-e) and the per-shock SI panels.

The functions below are line-faithful to the analysis scripts that produced the
manuscript figures; the only difference is that the inputs are read from the
shipped aggregate tables in data/fig_data/ instead of being recomputed from
POI-level records.

  - draw_cdf: CDF panels (Fig 1b/c). Each curve is the 100-point evaluation
    grid of the per-MSA empirical CDF of relative changes (display window:
    0.5th-99.5th percentile of each MSA's sample).
  - pattern_and_violin: sector-pattern panels (Fig 1d/e and SI). Per MSA and
    sector, the share of venues in the severe tail (own top/bottom 30%);
    grey per-MSA curves, the cross-MSA average pattern on top, and an inset
    violin of each MSA pattern's Spearman correlation with the average.
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from scipy.stats import spearmanr
import seaborn as sns

PKG = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, PKG)
import constants  # noqa: E402

FIG_DATA = os.path.join(PKG, "data", "fig_data")
OUTDIR = os.path.join(PKG, "output")

# figure text uses Gill Sans when available (see font_utils.py);
# numeric tick labels keep the matplotlib default look
from font_utils import GILL_FAMILY
if GILL_FAMILY:
    plt.rcParams["font.family"] = GILL_FAMILY


def numeric_ticks_to_default(ax):
    # numeric tick labels keep the matplotlib default look; other text uses Gill Sans when available
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        try:
            float(lab.get_text().replace("\u2212", "-"))
        except ValueError:
            continue
        lab.set_fontfamily("DejaVu Sans")


def draw_cdf(curves, xlabel, ncol, fig_savepath, desired):
    """curves: list of (label, x, y, ecdf0); sorted here by ecdf(0), descending."""
    combined = sorted(curves, key=lambda t: t[3], reverse=True)
    plt.figure(figsize=(15, 4))
    cmap = plt.get_cmap("tab20")
    all_zeros = []
    for i, (lab, x, y, zero) in enumerate(combined):
        plt.plot(x, y, label=lab, color=cmap(i % 20))
        if i == 0 or i == len(combined) - 1:
            plt.scatter(0, zero, marker="^", c="r", s=90, zorder=5)
        all_zeros.append(zero)
    print("ecdf(0) min/max:", round(min(all_zeros), 4), round(max(all_zeros), 4))
    plt.axvline(0, color="grey", linestyle="--")
    plt.axhline(min(all_zeros), color="grey", linestyle="--")
    plt.axhline(max(all_zeros), color="grey", linestyle="--")
    if desired == "smaller":
        plt.fill_betweenx(np.linspace(0, 1, 100), -1, 0, color="lightcoral", alpha=0.5)
        plt.xlim(left=-1)
    elif desired == "greater":
        plt.fill_betweenx(np.linspace(0, 1, 100), 0, 1, color="lightcoral", alpha=0.5)
        plt.xlim(right=1)
    plt.ylim(0, 1)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.xlabel(xlabel, fontsize=23)
    plt.ylabel("Cumulative Probability", fontsize=19)
    leg = plt.legend(ncol=ncol, fontsize=13, handlelength=0, handletextpad=0,
                     fancybox=0, labelcolor="linecolor", columnspacing=0.8)
    # handlelength=0 collapses each line handle to a zero-length path that still
    # rasterizes as a dot — zero the linewidth so nothing is drawn
    for h in leg.legend_handles:
        h.set_linewidth(0)
    numeric_ticks_to_default(plt.gca())
    plt.savefig(fig_savepath, bbox_inches="tight")
    plt.close()
    print("Saved:", fig_savepath)


def pattern_and_violin(sector_dict, group_labels, metric_col, ylabel, figbase,
                       inset=True):
    """sector_dict: {msa_label: {sector: proportion}}. Identical to the analysis
    script's inset branch (the form used in the manuscript figures)."""
    cat_list = sorted(set().union(*[set(sector_dict[g].keys()) for g in group_labels]))
    rows = []
    for cat in cat_list:
        vals = [sector_dict[g].get(cat, np.nan) for g in group_labels]
        rows.append({"cat": cat, "avg": np.nanmean(vals)})
    avg_df = pd.DataFrame(rows).sort_values("avg").reset_index(drop=True)
    ref_order = list(avg_df["cat"])
    corr_list = []
    for g in group_labels:
        pat = [sector_dict[g].get(c, np.nan) for c in ref_order]
        avg = list(avg_df["avg"])
        ok = ~np.isnan(pat) & ~np.isnan(avg)
        corr_list.append(spearmanr(np.array(pat)[ok], np.array(avg)[ok]).correlation)
    print(f"corr {metric_col}: mean={np.mean(corr_list):.3f} min={np.min(corr_list):.3f}")

    plt.figure(figsize=(14, 6))
    x = np.arange(len(avg_df))
    # grey per-MSA curves first (behind), average pattern on top
    for g in group_labels:
        pat = [sector_dict[g].get(c, np.nan) for c in ref_order]
        plt.plot(x, pat, marker="o", markersize=5, color="grey", alpha=0.2,
                 markerfacecolor="lightgrey", zorder=1)
    plt.plot(x, avg_df["avg"], color="black", lw=1.2, zorder=3)
    for xi, yi in zip(x, avg_df["avg"]):
        plt.plot(xi, yi, marker="o", markersize=9,
                 color=constants.color_palette[constants.mergedcat2num_dict[avg_df.loc[xi, "cat"]] - 1],
                 markeredgecolor="black", markeredgewidth=0.8,
                 linestyle="None", zorder=4)
    plt.xticks(x, avg_df["cat"], rotation=-90, fontsize=14)
    plt.yticks(fontsize=17)
    plt.ylabel(ylabel, fontsize=21)
    numeric_ticks_to_default(plt.gca())
    # violin as an upper-left inset inside the pattern panel, matching the
    # published Fig 1 composite ("The upper-left subfigure shows the
    # correlation between single-MSA patterns and the mean pattern");
    # the violin panel keeps its standalone 2:1 aspect (6x3 in) — size the
    # inset in physical inches, then convert to axes fraction
    fig = plt.gcf()
    ax = plt.gca()
    pos = ax.get_position()
    ax_w_in = pos.width * fig.get_size_inches()[0]
    ax_h_in = pos.height * fig.get_size_inches()[1]
    w_in = 3.6
    w_frac = w_in / ax_w_in
    h_frac = (w_in / 2) / ax_h_in
    ax_ins = ax.inset_axes([0.025, 0.96 - h_frac, w_frac, h_frac])
    sns.violinplot(data=corr_list, inner="point", color="lightcoral",
                   orient="h", ax=ax_ins)
    ax_ins.set_xlim(0, 1)
    ax_ins.set_yticks([])
    ax_ins.set_xlabel("Correlation with Average Pattern", fontsize=16)
    ax_ins.tick_params(axis="x", labelsize=14)
    mean_val = float(np.mean(corr_list))
    ax_ins.axvline(mean_val, color="black", lw=1.2, ls="--", zorder=5)
    trans = blended_transform_factory(ax_ins.transData, ax_ins.transAxes)
    ax_ins.text(mean_val - 0.02, 0.88, f"mean = {mean_val:.2f}", fontsize=14,
                color="black", ha="right", transform=trans)
    numeric_ticks_to_default(ax_ins)
    plt.savefig(figbase + ".pdf", bbox_inches="tight")
    plt.close()
    print("Saved:", figbase + ".pdf (pattern + violin inset)")
    return avg_df, corr_list


def load_cdf_curves(metric):
    """metric: 'seg' or 'mob'. Returns list of (label, x, y, ecdf0)."""
    df = pd.read_csv(os.path.join(FIG_DATA, "fig1_cdf.csv"))
    df = df[df["metric"] == metric]
    curves = []
    for lab, g in df.groupby("msa", sort=False):
        g = g.sort_values("point")
        curves.append((lab, g["x"].to_numpy(), g["y"].to_numpy(),
                       float(g["ecdf0"].iloc[0])))
    return curves


def load_sector_dicts(metric):
    """metric: 'seg' or 'mob'. Returns (sector_dict, group_labels)."""
    df = pd.read_csv(os.path.join(FIG_DATA, "fig1_sector_patterns.csv"))
    col = "seg_proportion" if metric == "seg" else "mob_proportion"
    sector_dict, labels = {}, []
    for lab, g in df.groupby("msa", sort=False):
        sector_dict[lab] = dict(zip(g["sector"], g[col]))
        labels.append(lab)
    return sector_dict, labels
