#!/usr/bin/env python
"""Main-text Figure 3, bar charts: per-MSA nested-model R^2.

For each of the 10 COVID-19 MSAs, four nested OLS models are fit on the
sector-level table (66 sectors per MSA); bar height = model R^2. The variable
entry order follows the outcome's own regression table (Table 1 vs Table 2):
  segregation increase: pre-disaster segregation, pre-disaster mobility,
                        bridge index, centrality
  mobility reduction:   pre-disaster mobility, pre-disaster segregation,
                        bridge index, centrality
The Model-4 equation block sits at the upper left, one line per beta term, each
line in the matching bar color ("+" alignment by measured prefix width).

Data: data/sector_tables/covid_sector_design.csv
Outputs: output/regression_r2_change_seg.pdf, output/regression_r2_change_mob.pdf
Run from the package root:  python3 figures_main/fig3_bars.py
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)
import font_utils  # noqa: E402

DESIGN = os.path.join(PKG, "data", "sector_tables", "covid_sector_design.csv")
OUTDIR = os.path.join(PKG, "output")

MSAS = sorted(["NewYork", "LosAngeles", "Chicago", "Dallas", "Houston",
               "Washington", "Philadelphia", "Atlanta", "Miami", "Phoenix"])
DISP = {"NewYork": "New York", "LosAngeles": "Los Angeles"}
COLOR_LIST = ['#b3cede', '#78aac8', '#4884af', '#225b91']

NEST = {"seg": ["income_seg_normal", "mob_normal", "bridge_index", "centrality"],
        "mob": ["mob_normal", "income_seg_normal", "bridge_index", "centrality"]}

PREFIX = {"seg": "Segregation increase $\\ =\\ \\alpha$",
          "mob": "Mobility reduction $\\ =\\ \\alpha$"}
LINES = {
    "seg": ["Segregation increase $\\ =\\ \\alpha$ + $\\beta_{1}$ Pre-disaster segregation",
            "+ $\\beta_{2}$ Pre-disaster mobility",
            "+ $\\beta_{3}$ Bridge index",
            "+ $\\beta_{4}$ Centrality + $\\epsilon$"],
    "mob": ["Mobility reduction $\\ =\\ \\alpha$ + $\\beta_{1}$ Pre-disaster mobility",
            "+ $\\beta_{2}$ Pre-disaster segregation",
            "+ $\\beta_{3}$ Bridge index",
            "+ $\\beta_{4}$ Centrality + $\\epsilon$"],
}


def nested_r2(g, y):
    # variable entry order follows the outcome's own table (Table 1 vs Table 2 order)
    feats = NEST["seg" if y == "income_seg_change1" else "mob"]
    out = []
    for k in range(1, 5):
        cols = feats[:k]
        f = smf.ols(f"{y} ~ " + " + ".join(cols), data=g).fit()
        out.append(float(f.rsquared))
    return out


def add_equation_block(ax, fig, stem, gill_16):
    """4-line Model-4 equation, '+'-aligned via measured prefix width; per-line bar colors."""
    rd = fig.canvas.get_renderer()
    axw = ax.get_window_extent(rd).width
    axh = ax.get_window_extent(rd).height

    # width of PREFIX plus one trailing space: w(prefix+" i") - w("i") (kerning space-i = 0)
    t1 = ax.text(0, 0, PREFIX[stem] + " i", fontproperties=gill_16, alpha=0.01)
    t2 = ax.text(0, 0, "i", fontproperties=gill_16, alpha=0.01)
    fig.canvas.draw()
    w_prefix = t1.get_window_extent(rd).width - t2.get_window_extent(rd).width
    t1.remove()
    t2.remove()

    x0, y0 = 0.02, 0.984  # top of the block; keep patch inside the axes frame
    dx = w_prefix / axw
    dy = 22.5 / axh  # px per line (≈ natural line height of 16pt at dpi 100)
    pady = 4.0 / axh
    texts = []
    for i, s in enumerate(LINES[stem]):
        xi = x0 if i == 0 else x0 + dx
        texts.append(ax.text(xi, y0 - i * dy, s, transform=ax.transAxes,
                             ha='left', va='top', fontproperties=gill_16,
                             color=COLOR_LIST[i], zorder=21))
    fig.canvas.draw()
    ub = Bbox.union([t.get_window_extent(rd) for t in texts])
    uba = ax.transAxes.inverted().transform(ub.get_points())
    padx = 8.0 / axw
    patch = Rectangle((uba[0, 0] - padx, uba[0, 1] - pady),
                      uba[1, 0] - uba[0, 0] + 2 * padx,
                      uba[1, 1] - uba[0, 1] + 2 * pady,
                      fc='white', ec='none', alpha=0.92,
                      transform=ax.transAxes, zorder=20)
    ax.add_patch(patch)


def draw(r2_lists, stem, gill_30, gill_20, gill_16):
    x = np.arange(len(MSAS)) * 5
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    ax.grid(True, linestyle='--', axis='y', zorder=0)
    if stem == "seg":
        # headroom so the equation block clears the tallest bars beneath it
        # (Dallas Model 4 = 0.4239; block bottom ~0.77 axes -> need ylim >= ~0.55)
        ax.set_ylim(0, 0.56)
    for i, r2s in enumerate(r2_lists):
        ax.bar(x + i, r2s, label=f'Model {i+1}', color=COLOR_LIST[i], zorder=10)
    plt.xticks(x + 1.5, [DISP.get(m, m) for m in MSAS], rotation=30, ha='right',
               fontproperties=gill_30)
    plt.yticks(fontproperties=gill_30)
    plt.ylabel('R²', fontproperties=gill_20)
    add_equation_block(ax, fig, stem, gill_16)
    out = os.path.join(OUTDIR, f"regression_r2_change_{stem}.pdf")
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"saved {out}")


if __name__ == "__main__":
    gill_30 = font_utils.gill(22)
    gill_20 = font_utils.gill(28)
    gill_16 = font_utils.gill(16)
    df = pd.read_csv(DESIGN)
    os.makedirs(OUTDIR, exist_ok=True)

    seg_lists, mob_lists = [], []
    for m in MSAS:
        g = df[df.msa == m]
        assert len(g) == 66, (m, len(g))
        seg_lists.append(nested_r2(g, "income_seg_change1"))
        mob_lists.append(nested_r2(g, "mob_change1"))
        print(f"{m:14s} seg R2 {np.round(seg_lists[-1], 4)}  mob R2 {np.round(mob_lists[-1], 4)}")

    # transpose to per-model lists (original code's format)
    draw([list(v) for v in zip(*seg_lists)], "seg", gill_30, gill_20, gill_16)
    draw([list(v) for v in zip(*mob_lists)], "mob", gill_30, gill_20, gill_16)
