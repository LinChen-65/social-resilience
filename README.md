# Code for "Urban mobility network centrality predicts social resilience"

## Environment

Tested with Python 3.11. Install dependencies with:

```
pip install -r requirements.txt
```

## Fonts

The manuscript's figures are typeset in Gill Sans, a commercial font that is
not redistributed here. To reproduce the exact typography, place
`Gill-Sans-Regular.ttf` (and optionally `Gill-Sans-SemiBold.ttf`) in `fonts/`;
otherwise the matplotlib default font is used. Data, statistics, and layout
are unaffected.

## One-click reproduction

```
bash run_all.sh
```

or run any script individually from the package root as listed below.
All outputs are written to `output/` (tables to `output/tables/`).

## Main figures

```
# Figure 1b,1c (CDFs, 18 MSAs) and Figure 1d,1e (sector patterns, COVID-19)
python3 figures_main/fig1_bcde.py

# Figure 2a (sector network, Philadelphia)
python3 figures_main/fig2a_network.py

# Figure 2b-g (centrality vs outcomes; Philadelphia, Los Angeles, Miami)
python3 figures_main/fig2_bg.py

# Figure 3 (nested-model R2 bars; dominance-analysis pies, Philadelphia)
python3 figures_main/fig3_bars.py
python3 figures_main/fig3_pies.py

# Figure 4b-f (spatial/accessibility characteristics, 16 unique MSAs)
python3 figures_main/fig4_bf.py

# Figure 4g-j (core vs peripheral venues, COVID-19)
python3 figures_main/fig4_gj.py
```

## Supplementary figures

```
# Supplementary Figures 1-4 (per-shock sector patterns: Hurricane Eta, CA Wildfire)
python3 figures_si/si_fig1_4.py

# Supplementary Figures 5-6 (centrality vs outcomes per disaster MSA)
python3 figures_si/si_fig5_6.py

# Supplementary Figures 7-8 (core vs peripheral venues under the two disasters)
python3 figures_si/si_fig7_8.py

# Supplementary Figure 9 (reweighted vs original centrality, 18 networks)
python3 figures_si/si_fig9.py
```

## Tables

```
# Manuscript Tables 1-2 (pooled COVID-19 regressions) and
# Supplementary Tables 2-5 (pooled regressions for the two natural disasters)
python3 tables/pooled_regressions.py

# Supplementary robustness tables (attributes, accessibility controls,
# winsorizing, panel/multilevel, recovery window, reweighting, alternative
# indices, alternative centrality measures, dropping Shelter & Housing)
python3 tables/si_tables.py

# Per-MSA regressions (18 MSA-shock combinations x 2 outcomes)
python3 tables/per_msa_regressions.py
```

Package table files are named by content. Mapping to the manuscript:

| Manuscript | Package output |
|---|---|
| Supplementary Table 1 (MSAs, windows) | tables/si_msa_list.tex |
| Supplementary Tables 2-5 (pooled disasters) | tables/pooled_disaster_SI.tex |
| Supplementary Table 6 (per-MSA regressions) | tables/per_msa_regressions.tex (+ .csv) |
| Supplementary Table 7 (social attributes) | si_attributes.csv |
| Supplementary Table 8 (accessibility controls) | si_accessibility_controls.csv |
| Supplementary Table 9 (winsorizing) | si_winsorize.csv |
| Supplementary Table 10 (panel/multilevel) | si_panel_multilevel.csv |
| Supplementary Table 11 (recovery window) | si_recovery_window.csv |
| Supplementary Table 12 (reweighting) | si_reweighting.csv |
| Supplementary Table 13 (segregation indices) | si_segregation_indices.csv |
| Supplementary Table 14 (centrality measures) | si_centrality_measures.csv |
| Supplementary Table 15 (drop Shelter & Housing) | si_drop_shelter.csv |

(the csv grids live in data/sector_tables/si_tables/ and are assembled into
tables/si_tables.tex by tables/si_tables.py)

## Data

```
data/
  sector_tables/            sector-level analysis tables (66 sectors per MSA)
    covid_sector_design.csv       COVID-19 pooled design matrix (10 MSAs x 66)
    disaster_sector_design.csv    Hurricane Eta + CA Wildfire design matrix
    canonical_pooled_regressions.csv  reference values for the built-in gate
    si_msa_list.csv               MSA list and time windows
    si_tables/                    data grids of the robustness tables
  fig_data/                 figure-ready aggregates
    fig1_cdf.csv                  100-point CDF evaluation grids (per MSA)
    fig1_sector_patterns.csv      per-MSA per-sector severe-tail proportions
    fig2_panels_sector.csv        sector tables for the Fig 2 panels
    fig2_fitlines.csv             bootstrap fitted-line parameters (Fig 2)
    si56_sector.csv               sector tables for Supplementary Figures 5-6
    si56_fitlines.csv             bootstrap fitted-line parameters (SI 5-6)
    fig4bf_5metrics.csv           group means of the five spatial/accessibility metrics
    fig4gj_summary.csv            group medians and 95% CIs (Fig 4g-j, SI 7-8)
    reweight_centrality.csv       CBG-reweighted eigenvector centrality
  network/                  66-node sector network (anonymized integer ids)
```

Fitted lines in Fig 2 and Supplementary Figures 5-6 are the paper's bootstrap
fits (mean of 10 OLS fits on 90% venue subsamples per sector, 95% CI = 1.96*SE);
their parameters are shipped in `fig2_fitlines.csv` / `si56_fitlines.csv`.
Spearman correlations and all regression statistics are recomputed from the
sector-level tables at run time.
