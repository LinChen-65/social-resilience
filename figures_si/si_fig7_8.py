#!/usr/bin/env python
"""Supplementary Figures 7-8: core vs peripheral venues under the two natural
disasters (same panels as main-text Fig 4g-j, with panel letters a-d).

  SI Fig 7  core_peri_comparison_hurricane_eta_2020.pdf
            (Miami, Tampa, Cape Coral, Sarasota)
  SI Fig 8  core_peri_comparison_wildfire_california_2018_batch2.pdf
            (Los Angeles, Oxnard, San Francisco, Sacramento)

Data: data/fig_data/fig4gj_summary.csv (per-MSA group medians and CIs)
Run from the package root:  python3 figures_si/si_fig7_8.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fig4_common import (OUTDIR, draw_core_peri_bars, load_gj_summary,
                         per_msa_from_summary, wilcoxon_check)

SETS = {
    "HurricaneEta": dict(
        names=["Miami", "Tampa", "Cape Coral", "Sarasota"],
        stem="core_peri_comparison_hurricane_eta_2020"),
    "CAWildfire": dict(
        names=["Los Angeles", "Oxnard", "San Francisco", "Sacramento"],
        stem="core_peri_comparison_wildfire_california_2018_batch2"),
}


def main():
    import matplotlib
    matplotlib.use("Agg")
    os.makedirs(OUTDIR, exist_ok=True)

    df = load_gj_summary()
    for shock, cfg in SETS.items():
        per_msa = per_msa_from_summary(df, shock, cfg["names"], ["pre", "in"])
        wilcoxon_check(per_msa, [("pre", "pre"), ("in", "in")])
        fig = draw_core_peri_bars(per_msa, cfg["names"], ["pre", "in"],
                                  letters=True)
        out = os.path.join(OUTDIR, cfg["stem"])
        fig.savefig(out + ".pdf", bbox_inches="tight")
        print(f"Saved: {out}.pdf\n", flush=True)


if __name__ == "__main__":
    main()
