#!/usr/bin/env python
"""Main-text Figure 3, pie charts: relative importance of the Model-4 predictors
(dominance analysis) for Philadelphia, COVID-19.

Model 4: y ~ income_seg_normal + mob_normal + bridge_index + centrality
(X z-standardized within the MSA; y raw — R2-based relative weights are
scale-invariant). Importance = average R2 contribution across all predictor
orderings (dominance analysis), normalized to 100%.

Data: data/sector_tables/covid_sector_design.csv
Outputs: output/regression_segchange_percentage_relative_importance_Philadelphia.pdf
         output/regression_mobchange_percentage_relative_importance_Philadelphia.pdf
Run from the package root:  python3 figures_main/fig3_pies.py
"""
import os

import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dominance_analysis import Dominance

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN = os.path.join(PKG, "data", "sector_tables", "covid_sector_design.csv")
OUTDIR = os.path.join(PKG, "output")

FEATS = ["income_seg_normal", "mob_normal", "bridge_index", "centrality"]
LABEL = {"centrality": "Centrality", "mob_normal": "Pre-disaster\nmobility",
         "income_seg_normal": "Pre-disaster\nsegregation", "bridge_index": "Bridge\nindex"}
COLORS = ['#225b91', '#4884af', '#78aac8', '#b3cede']


def draw(df, y_col, stem):
    d = df.copy()
    for c in FEATS:  # within-MSA standardization, mirroring the original analysis
        d[c] = (d[c] - d[c].mean()) / (d[c].std() or 1.0)
    m = sm.OLS(d[y_col], sm.add_constant(d[FEATS])).fit()
    print(f"[{stem}] n={int(m.nobs)}  centrality {m.params['centrality']:+.4f} "
          f"(p={m.pvalues['centrality']:.3g})  R2={m.rsquared:.4f}")

    dom = Dominance(data=d[FEATS + [y_col]], target=y_col, objective=1)
    incr = dom.incremental_rsquare()  # {feature: percentage incremental R2}
    st = pd.DataFrame({"variable": list(incr.keys()),
                       "incr_r2": list(incr.values())})
    # relative weights sum to the model R2; normalize to 100% for the pie
    st["Percentage Relative Importance"] = st["incr_r2"] / st["incr_r2"].sum() * 100
    st = st.sort_values("Percentage Relative Importance", ascending=False)
    # labels generated from the feature-name column itself (never positional)
    st["label"] = st["variable"].map(LABEL)
    assert st["label"].notna().all(), f"unmapped feature in {st['variable'].tolist()}"
    print(st[["variable", "incr_r2", "Percentage Relative Importance"]].round(3).to_string(index=False))

    plt.figure(figsize=(8, 6))
    plt.pie(st["Percentage Relative Importance"],
            labels=st["label"], autopct='%1.1f%%',
            startangle=0, counterclock=True, textprops={'fontsize': 14}, colors=COLORS)
    plt.axis('equal')
    out = os.path.join(OUTDIR, f"regression_{stem}_percentage_relative_importance_Philadelphia.pdf")
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"saved {out}\n")


if __name__ == "__main__":
    df = pd.read_csv(DESIGN)
    df = df[df.msa == "Philadelphia"].dropna(subset=FEATS + ["income_seg_change1", "mob_change1"])
    assert len(df) == 66, len(df)
    os.makedirs(OUTDIR, exist_ok=True)
    draw(df, "income_seg_change1", "segchange")
    draw(df, "mob_change1", "mobchange")
