#!/bin/bash
# Reproduce every figure and table of the manuscript and SI.
# Run from the package root:  bash run_all.sh
set -e
cd "$(dirname "$0")"

echo "===== Main figures ====="
python3 figures_main/fig1_bcde.py
python3 figures_main/fig2a_network.py
python3 figures_main/fig2_bg.py
python3 figures_main/fig3_bars.py
python3 figures_main/fig3_pies.py
python3 figures_main/fig4_bf.py
python3 figures_main/fig4_gj.py

echo "===== Supplementary figures ====="
python3 figures_si/si_fig1_4.py
python3 figures_si/si_fig5_6.py
python3 figures_si/si_fig7_8.py
python3 figures_si/si_fig9.py

echo "===== Tables ====="
python3 tables/pooled_regressions.py
python3 tables/si_tables.py
python3 tables/per_msa_regressions.py

echo "===== All done. Outputs in output/ ====="
