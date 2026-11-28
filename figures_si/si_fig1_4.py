#!/usr/bin/env python
"""Supplementary Figures 1-4: per-shock sector patterns with correlation violins.

  SI Fig 1  fig1d_seg_hurricane4.pdf   (2020 Hurricane Eta, 4 MSAs)
  SI Fig 2  fig1e_mob_hurricane4.pdf
  SI Fig 3  fig1d_seg_wildfire4.pdf    (2018 California Wildfire, 4 MSAs)
  SI Fig 4  fig1e_mob_wildfire4.pdf

Data: data/fig_data/fig1_sector_patterns.csv
Run from the package root:  python3 figures_si/si_fig1_4.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fig1_common import OUTDIR, load_sector_dicts, pattern_and_violin


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    for metric, ylabel, stem in (
            ("seg", "Places with Severe Segregation Increase", "fig1d_seg"),
            ("mob", "Places with Severe Mobility Reduction", "fig1e_mob")):
        sector_dict, labels = load_sector_dicts(metric)
        for grp, gname in (("Hurricane", "hurricane4"), ("Wildfire", "wildfire4")):
            sub = [m for m in labels if m.startswith(grp + ":")]
            pattern_and_violin({m: sector_dict[m] for m in sub}, sub, metric,
                               ylabel,
                               os.path.join(OUTDIR, f"{stem}_{gname}"),
                               inset=True)


if __name__ == "__main__":
    main()
