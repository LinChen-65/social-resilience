#!/usr/bin/env python
"""Main-text Figure 1, panels b-e.

  Fig 1b  CDF of relative segregation increase, all 18 studied MSAs
  Fig 1c  CDF of relative mobility reduction, all 18 studied MSAs
  Fig 1d  sector pattern of severe segregation increase (10 COVID-19 MSAs),
          with the cross-MSA correlation violin as an upper-left inset
  Fig 1e  same for severe mobility reduction

Data: data/fig_data/fig1_cdf.csv, data/fig_data/fig1_sector_patterns.csv
Outputs: output/fig1b_seg_cdf_3disasters.pdf, output/fig1c_mob_cdf_3disasters.pdf,
         output/fig1d_seg_covid10.pdf, output/fig1e_mob_covid10.pdf
Run from the package root:  python3 figures_main/fig1_bcde.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fig1_common import (OUTDIR, draw_cdf, load_cdf_curves, load_sector_dicts,
                         pattern_and_violin)


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    draw_cdf(load_cdf_curves("seg"),
             "Relative Segregation Increase w.r.t. Pre-disaster", 2,
             os.path.join(OUTDIR, "fig1b_seg_cdf_3disasters.pdf"),
             desired="smaller")
    draw_cdf(load_cdf_curves("mob"),
             "Relative Mobility Reduction w.r.t. Pre-disaster", 2,
             os.path.join(OUTDIR, "fig1c_mob_cdf_3disasters.pdf"),
             desired="greater")

    for metric, ylabel, stem in (
            ("seg", "Places with Severe Segregation Increase", "fig1d_seg_covid10"),
            ("mob", "Places with Severe Mobility Reduction", "fig1e_mob_covid10")):
        sector_dict, labels = load_sector_dicts(metric)
        covid = [m for m in labels if m.startswith("COVID:")]
        pattern_and_violin({m: sector_dict[m] for m in covid}, covid, metric,
                           ylabel, os.path.join(OUTDIR, stem), inset=True)


if __name__ == "__main__":
    main()
