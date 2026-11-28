#!/usr/bin/env python
"""Shared helpers for the Figure 4 family (core vs peripheral venues)."""
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from font_utils import gill

PKG = os.path.dirname(os.path.abspath(__file__))
FIG_DATA = os.path.join(PKG, "data", "fig_data")
OUTDIR = os.path.join(PKG, "output")

gill_sans_32 = gill(32)
gill_sans_24 = gill(24)
gill_sans_22 = gill(22)
gill_sans_bold_32 = gill(32, semibold=True)

CORE_X, PERI_X = 0.5, 1.0

PANEL_ORDER = ["visit_distance", "dwell", "covered_cbgs", "hourly_entropy"]
LABELS = {"visit_distance": "Median Visitation Distance (km)",
          "dwell": "Median dwell time (min)",
          "covered_cbgs": "Median of covered CBGs",
          "hourly_entropy": "Entropy of hourly popularity"}

COVID_MSAS = ["NewYork", "LosAngeles", "Chicago", "Dallas", "Houston",
              "Washington", "Philadelphia", "Atlanta", "Miami", "Phoenix"]


def wilcoxon_with_effect(x, alternative="two-sided"):
    """Wilcoxon signed-rank test against 0, with effect size r = |z| / sqrt(n).
    Normal approximation for z; for small n this is a reasonable summary."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x != 0]  # Wilcoxon drops zero-differences; make it explicit
    n = len(x)
    if n < 5:
        return {"n": n, "stat": np.nan, "p": np.nan, "r": np.nan}
    res = wilcoxon(x, zero_method="wilcox", alternative=alternative)
    W = res.statistic
    p = res.pvalue
    mu = n * (n + 1) / 4
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - mu) / sigma
    return {"n": n, "stat": float(W), "p": float(p), "r": abs(z) / np.sqrt(n)}


def wilcoxon_exact_and_approx(diff):
    """Two-sided Wilcoxon signed-rank: scipy approximation plus exact sign-flip
    enumeration of W+ (identical when no ties). Returns (p_approx, p_exact, r, n)."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff) & (diff != 0)]
    n = len(diff)
    res = wilcoxon(diff, alternative="two-sided")
    z = (float(res.statistic) - n * (n + 1) / 4.0) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    ranks = pd.Series(np.abs(diff)).rank().values
    wpos = ranks[diff > 0].sum()
    dist = np.array([sum(r for r, g in zip(ranks, signs) if g)
                     for signs in itertools.product([0, 1], repeat=n)])
    p_exact = 2 * min((dist >= wpos).mean(), (dist <= wpos).mean(), 0.5)
    return float(res.pvalue), float(p_exact), abs(z) / np.sqrt(n), n


def load_gj_summary():
    return pd.read_csv(os.path.join(FIG_DATA, "fig4gj_summary.csv"))


def per_msa_from_summary(df, shock, names, periods):
    """Rebuild the {feature: {period: {core/peri/core_err/peri_err: [...]}}}
    structure for one shock, with venues ordered as `names`."""
    sub0 = df[df["shock"] == shock]
    per_msa = {f: {p: dict(core=[], peri=[], core_err=[], peri_err=[])
                   for p in periods} for f in PANEL_ORDER}
    for feat in PANEL_ORDER:
        for p in periods:
            d = sub0[(sub0["feature"] == feat) & (sub0["period"] == p)].sort_values("i")
            assert d["msa"].tolist() == names, (shock, feat, p, d["msa"].tolist())
            for col in ("core", "peri", "core_err", "peri_err"):
                per_msa[feat][p][col] = d[col].tolist()
    return per_msa


def wilcoxon_check(per_msa, periods):
    print("\n===== Wilcoxon: core vs peri (within-MSA median diff) =====")
    for feat in PANEL_ORDER:
        for period, plabel in periods:
            core = np.array(per_msa[feat][period]["core"])
            peri = np.array(per_msa[feat][period]["peri"])
            w = wilcoxon_with_effect(core - peri, alternative="two-sided")
            print(f"  {feat:<16} {plabel:<4} core={np.median(core):7.2f} "
                  f"peri={np.median(peri):7.2f} p={w['p']:.4g} r={w['r']:.3f}")


def draw_core_peri_bars(per_msa, names, periods, letters=False):
    """2x2 grid strictly following the original visualize_core_peri_*_multimsa.py
    paper figures: each panel keeps the original 14x6 proportions; per period slot
    the SHORTER bar is drawn on top; original colors/alphas (peri pre
    cornflowerblue a=0.8, core pre salmon a=0.8, peri in royalblue opaque, core in
    firebrick a=0.8), black edges, capsize=5; single fig-level legend, ncol=4."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(28, 14.6))
    PW, PH = 12.55 / 28, 5.45 / 14.6
    POS = [(0.0500, 0.5445), (0.5446, 0.5445),   # row 1: distance, dwell
           (0.0500, 0.0890), (0.5446, 0.0890)]   # row 2: covered CBGs, entropy
    axes = [fig.add_axes([l, b, PW, PH]) for (l, b) in POS]
    x = np.arange(len(names))
    bw = 0.35
    for ax, feat in zip(axes, PANEL_ORDER):
        d = per_msa[feat]
        for offset, period in [(-bw / 2, periods[0]), (bw / 2, periods[1])]:
            for i in range(len(names)):
                pair = sorted(
                    [(d[period]["peri"][i], d[period]["peri_err"][i],
                      "cornflowerblue" if period == periods[0] else "royalblue",
                      0.8 if period == periods[0] else 1.0),
                     (d[period]["core"][i], d[period]["core_err"][i],
                      "salmon" if period == periods[0] else "firebrick", 0.8)],
                    key=lambda s: -s[0])  # taller first, shorter on top
                for v, e, c, a in pair:
                    ax.bar(x[i] + offset, v, bw, yerr=e, color=c, alpha=a,
                           edgecolor="black", capsize=5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel(LABELS[feat], fontproperties=gill_sans_32)
        for lab in ax.get_xticklabels():
            lab.set_fontproperties(gill_sans_24)
        for lab in ax.get_yticklabels():
            lab.set_fontproperties(gill_sans_22)
    if letters:
        for ax, letter in zip(axes, ["a", "b", "c", "d"]):
            ax.text(-0.075, 1.008, letter, transform=ax.transAxes, ha="center",
                    va="bottom", fontproperties=gill_sans_bold_32)
    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(facecolor="cornflowerblue", edgecolor="black", alpha=0.8,
                              label="Peripheral Venues, pre-disaster"),
               mpatches.Patch(facecolor="salmon", edgecolor="black", alpha=0.8,
                              label="Core Venues, pre-disaster"),
               mpatches.Patch(facecolor="royalblue", edgecolor="black",
                              label="Peripheral Venues, in-disaster"),
               mpatches.Patch(facecolor="firebrick", edgecolor="black", alpha=0.8,
                              label="Core Venues, in-disaster")]
    fig.legend(handles=handles, fontsize=20, ncol=4, loc="upper center", frameon=False,
               bbox_to_anchor=(0.5, 0.995))
    return fig
