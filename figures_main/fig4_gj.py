#!/usr/bin/env python
"""Main-text Figure 4, panels g-j: core vs peripheral venues, COVID-19, 10 MSAs.

2x2 panels (g visit distance, h dwell time, i covered CBGs, j hourly popularity
entropy). Per MSA four bars (peri pre / core pre / peri in / core in) with 95%-CI
error bars; statistics printed: two-sided Wilcoxon signed-rank on within-MSA
median differences.

Data: data/fig_data/fig4gj_summary.csv (per-MSA group medians and CIs)
Output: output/core_peri_comparison_covid.pdf
Run from the package root:  python3 figures_main/fig4_gj.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fig4_common import (COVID_MSAS, OUTDIR, draw_core_peri_bars,
                         load_gj_summary, per_msa_from_summary, wilcoxon_check)


def main():
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(OUTDIR, exist_ok=True)

    df = load_gj_summary()
    per_msa = per_msa_from_summary(df, "COVID", COVID_MSAS, ["normal", "covid"])
    wilcoxon_check(per_msa, [("normal", "pre"), ("covid", "in")])

    fig = draw_core_peri_bars(per_msa, COVID_MSAS, ["normal", "covid"],
                              letters=False)
    out = os.path.join(OUTDIR, "core_peri_comparison_covid")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    print(f"\nSaved: {out}.pdf")


if __name__ == "__main__":
    main()
