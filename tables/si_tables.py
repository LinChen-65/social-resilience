#!/usr/bin/env python
"""Robustness tables of the Supplementary Information: assemble the LaTeX
tables from the shipped per-table csv grids (data/sector_tables/si_tables/).
Each csv holds the table's data rows exactly as typeset (row-label columns +
one column per data column). All scaffolding (captions, headers, notes) lives
in this script. File and label names are content-based; the mapping to the
manuscript's Supplementary Table numbers is given in README.md.

Also emits the MSA-list table (shock events, studied MSAs, time windows) from
data/sector_tables/si_msa_list.csv.

Outputs: output/tables/si_tables.tex, output/tables/si_msa_list.tex
Run from the package root:  python3 tables/si_tables.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DATA = os.path.join(PKG, "data", "sector_tables")
OUTDIR = os.path.join(PKG, "output", "tables")
os.makedirs(OUTDIR, exist_ok=True)

NOTE = "$^{***}$ p<0.001, $^{**}$ p<0.01, $^{*}$ p<0.05."

# per-table scaffolding; {rows} is replaced by the csv data rows
SPECS = {
    "si_attributes": dict(
        caption="Centrality coefficients on segregation increase when visitor groups are defined by different social attributes. Entries are standardized centrality coefficients.",
        colspec="llllll",
        header=["\\hline",
                "Shock & Income & Race & Age & Education & Occupation \\\\ \\hline"],
        mid_hline=False),
    "si_accessibility_controls": dict(
        caption="Regressions with accessibility controls. $R^2$ is reported for the model with the accessibility measures and the baseline controls, without and with centrality, together with the standardized centrality coefficient in the full model.",
        colspec="llccc",
        header=["\\hline",
                " & & \\multicolumn{3}{c}{Models with accessibility controls} \\\\ \\cline{3-5}",
                "Shock & Outcome & $R^2$ (no centrality) & $R^2$ (+ centrality) & Centrality coefficient \\\\ \\hline"],
        mid_hline=False),
    "si_winsorize": dict(
        caption="Centrality coefficients after winsorizing the outcomes at the 1st and 99th percentiles. Entries are standardized centrality coefficients.",
        colspec="llc",
        header=["\\hline",
                " & & Standardized centrality coefficient \\\\ \\cline{3-3}",
                "Outcome & Shock & Winsorized (1/99) \\\\ \\hline"],
        mid_hline=True),
    "si_panel_multilevel": dict(
        caption="Centrality coefficients from a panel model with MSA fixed effects and from a multilevel model with a random intercept for each MSA. Entries are standardized centrality coefficients.",
        colspec="llcc",
        header=["\\hline",
                " & & \\multicolumn{2}{c}{Standardized centrality coefficient} \\\\ \\cline{3-4}",
                "Outcome & Shock & Panel model & Multilevel model \\\\ \\hline"],
        mid_hline=True),
    "si_recovery_window": dict(
        caption="Centrality coefficients in the post-shock recovery window, with changes measured relative to the pre-shock baseline. Entries are standardized centrality coefficients.",
        colspec="lllc",
        header=["\\hline",
                "Outcome & Shock & Recovery window & Coefficient \\\\ \\hline"],
        mid_hline=True),
    "si_reweighting": dict(
        caption="Centrality coefficients before and after reweighting visits by the inverse of each CBG's sampling rate. Entries are standardized centrality coefficients.",
        colspec="llcc",
        header=["\\hline",
                " & & \\multicolumn{2}{c}{Standardized centrality coefficient} \\\\ \\cline{3-4}",
                "Outcome & Shock & Original & Reweighted \\\\ \\hline"],
        mid_hline=True),
    "si_segregation_indices": dict(
        caption="Centrality coefficients on segregation increase under different segregation indices. Entries are standardized centrality coefficients.",
        colspec="lccc",
        header=["\\hline",
                " & \\multicolumn{3}{c}{Dependent variable: segregation increase during disaster} \\\\ \\cline{2-4}",
                "Shock & Original (S) & Entropy & Isolation \\\\ \\hline"],
        mid_hline=False),
    "si_centrality_measures": dict(
        caption="Centrality coefficients on segregation increase and mobility reduction under seven centrality measures. Entries are standardized centrality coefficients.",
        colspec="lcccccc",
        header=["\\hline",
                " & \\multicolumn{2}{c}{COVID-19} & \\multicolumn{2}{c}{Hurricane Eta} & \\multicolumn{2}{c}{California wildfire} \\\\ \\cline{2-7}",
                "Centrality & Seg.~increase & Mob.~reduction & Seg.~increase & Mob.~reduction & Seg.~increase & Mob.~reduction \\\\ \\hline"],
        mid_hline=False),
    "si_drop_shelter": dict(
        caption="Centrality coefficients after removing the Shelter and Housing category (Lessors of Real Estate) and rebuilding the sector network. Entries are standardized centrality coefficients.",
        colspec="llc",
        header=["\\hline",
                " & & Standardized centrality coefficient \\\\ \\cline{3-3}",
                "Outcome & Shock & Without Shelter and Housing \\\\ \\hline"],
        mid_hline=True),
}


def emit_table(name, spec, df):
    ncols = len([c for c in df.columns if c != "row"])
    lines = ["\\begin{table}[ht]", "\\centering",
             f"\\caption{{{spec['caption']}}}",
             f"\\label{{tab:{name}}}",
             f"\\begin{{tabular}}{{{spec['colspec']}}}"]
    lines += spec["header"]
    n = len(df)
    for i, (_, r) in enumerate(df.iterrows()):
        cells = [str(r[f"c{k + 1}"]) for k in range(ncols)]
        end = " \\\\ \\hline" if (i == n - 1 or (spec["mid_hline"] and i % 3 == 2)) else " \\\\"
        lines.append(" & ".join(cells) + end)
    lines.append(f"\\multicolumn{{{ncols}}}{{l}}{{{NOTE}}}")
    lines += ["\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


ORDER = ["si_attributes", "si_accessibility_controls", "si_winsorize",
         "si_panel_multilevel", "si_recovery_window", "si_reweighting",
         "si_segregation_indices", "si_centrality_measures", "si_drop_shelter"]


def main():
    tables = []
    for name in ORDER:
        df = pd.read_csv(os.path.join(DATA, "si_tables", f"{name}.csv"),
                         dtype=str, keep_default_na=False)
        tables.append(emit_table(name, SPECS[name], df))
    header = ["% Supplementary robustness tables.",
              "% Generated by tables/si_tables.py from data/sector_tables/si_tables/*.csv.",
              "% Requires: \\usepackage{multirow}", ""]
    out = os.path.join(OUTDIR, "si_tables.tex")
    with open(out, "w") as f:
        f.write("\n".join(header) + "\n\n".join(tables) + "\n")
    print(f"saved {out}")

    # ---- MSA list: shock events, studied MSAs, time windows ----
    t1 = pd.read_csv(os.path.join(DATA, "si_msa_list.csv"))
    lines = ["\\begin{table}[ht]", "\\centering",
             "\\caption{Shock events, studied MSAs, and time windows.}",
             "\\label{tab:si_msa_list}",
             "\\begin{tabular}{llll}", "\\hline",
             "Shock & Studied MSAs & Pre-shock window & Shock window \\\\ \\hline"]
    for _, r in t1.iterrows():
        lines.append(f"{r['shock']} & {r['msas']} & {r['pre_shock_window']} & "
                     f"{r['shock_window']} \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    out1 = os.path.join(OUTDIR, "si_msa_list.tex")
    with open(out1, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {out1}")


if __name__ == "__main__":
    main()
