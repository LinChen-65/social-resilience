#!/usr/bin/env python
"""
Pooled regression tables (manuscript Tables 1-2 and the disaster SI tables).

Nested 4-column pooled OLS for the three shocks:
  - data: data/sector_tables/covid_sector_design.csv (COVID-19, n = 660) and
          data/sector_tables/disaster_sector_design.csv (Hurricane Eta n = 254;
          CA Wildfire n = 257)
  - predictors z-standardized within each shock's pooled sample
  - MSA fixed effects C(msa) in ALL four columns
  - outcomes in loss direction: income_seg_change1 = segregation increase,
    mob_change1 = mobility reduction
  - stars: * p<0.05, ** p<0.01, *** p<0.001
  - p display: p<0.001 if p<0.001, else 3 decimals

Built-in gate: column (4) centrality coefficient must equal
canonical_pooled_regressions.csv fe_coef exactly
(COVID -0.0562/-0.0716; Eta -0.0246/-0.0265; wildfire -0.0112/-0.0222).

Outputs (output/tables/):
  pooled_table12.tex       — manuscript Tables 1/2 (COVID only)
  pooled_disaster_SI.tex   — SI equivalents for Hurricane Eta and CA Wildfire
  pooled_table12.csv       — machine-readable cell values

Run from the package root:
    python3 tables/pooled_regressions.py
"""
import os

import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DME = os.path.join(PKG, "data", "sector_tables")
DESIGN_COV = os.path.join(DME, "covid_sector_design.csv")
DESIGN_DIS = os.path.join(DME, "disaster_sector_design.csv")
CANON = os.path.join(DME, "canonical_pooled_regressions.csv")
OUTDIR = os.path.join(PKG, "output", "tables")
os.makedirs(OUTDIR, exist_ok=True)
OUT_CSV = os.path.join(OUTDIR, "pooled_table12.csv")
OUT_TEX = os.path.join(OUTDIR, "pooled_table12.tex")
OUT_TEX_SI = os.path.join(OUTDIR, "pooled_disaster_SI.tex")

ETA = ["Miami_33100", "Tampa_45300", "CapeCoral_15980", "Sarasota_35840"]
WILDFIRE = ["LosAngeles_31080", "Oxnard_37100", "SanFrancisco_41860",
            "Sacramento_40900"]

NEST = {"seg": [("income_seg_normal", "Pre-disaster segregation"),
                ("mob_normal", "Pre-disaster mobility"),
                ("bridge_index", "Bridge index"),
                ("centrality", "Centrality")],
        "mob": [("mob_normal", "Pre-disaster mobility"),
                ("income_seg_normal", "Pre-disaster segregation"),
                ("bridge_index", "Bridge index"),
                ("centrality", "Centrality")]}

TABLES = {
    "T1": dict(shock="COVID-19", outcome="seg", n_msa=10,
               caption=r"Regression table for \rev{segregation increase}, pooled across 10 MSAs, COVID-19.",
               label="tab:regression_segchange",
               band=r"Dependent variable: \rev{segregation increase} during disaster"),
    "T2": dict(shock="COVID-19", outcome="mob", n_msa=10,
               caption=r"Regression table for \rev{mobility reduction}, pooled across 10 MSAs, COVID-19.",
               label="tab:regression_mobchange",
               band=r"Dependent variable: \rev{mobility reduction} during disaster"),
    "T3": dict(shock="Hurricane Eta", outcome="seg", n_msa=4,
               caption=r"Regression table for \rev{segregation increase}, pooled across 4 MSAs, Hurricane Eta.",
               label="tab:regression_segchange_eta",
               band=r"Dependent variable: \rev{segregation increase} during disaster"),
    "T4": dict(shock="Hurricane Eta", outcome="mob", n_msa=4,
               caption=r"Regression table for \rev{mobility reduction}, pooled across 4 MSAs, Hurricane Eta.",
               label="tab:regression_mobchange_eta",
               band=r"Dependent variable: \rev{mobility reduction} during disaster"),
    "T5": dict(shock="CA Wildfire", outcome="seg", n_msa=7,
               caption=r"Regression table for \rev{segregation increase}, pooled across 4 MSAs, 2018 California wildfire.",
               label="tab:regression_segchange_wildfire",
               band=r"Dependent variable: \rev{segregation increase} during disaster"),
    "T6": dict(shock="CA Wildfire", outcome="mob", n_msa=7,
               caption=r"Regression table for \rev{mobility reduction}, pooled across 4 MSAs, 2018 California wildfire.",
               label="tab:regression_mobchange_wildfire",
               band=r"Dependent variable: \rev{mobility reduction} during disaster"),
}

TEX_GROUPS = [(OUT_TEX, ["T1", "T2"]), (OUT_TEX_SI, ["T3", "T4", "T5", "T6"])]


def zstd(df, cols):
    d = df.copy()
    for c in cols:
        s = d[c].std()
        d[c] = (d[c] - d[c].mean()) / (s if s else 1.0)
    return d


def star(p):
    # response-letter convention: *** p<0.001, ** p<0.01, * p<0.05
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ---------- LaTeX emission (manuscript table style) ----------
BAND, ROW_A, ROW_B = "225B91", "E7EAED", "CCD2D8"


def p_str(p):
    # display rule: true threshold - below 0.001 prints "p<0.001", else 3 decimals
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def cell(color, content, align="c", bold=False):
    body = f"\\textbf{{{content}}}" if bold else content
    return f"\\multicolumn{{1}}{{{align}|}}{{\\cellcolor[HTML]{{{color}}}{body}}}"


def tex_table(spec, feats, fits):
    lines = [r"\begin{table}[ht]", r"\centering",
             f"\\caption{{{spec['caption']}}}", f"\\label{{{spec['label']}}}",
             r"\resizebox{0.6\textwidth}{!}{%", r"\begin{tabular}{|lcccc|}", r"\hline",
             f"\\rowcolor[HTML]{{{BAND}}}",
             f"\\multicolumn{{5}}{{|c|}}{{\\cellcolor[HTML]{{{BAND}}}{{\\color[HTML]{{FFFFFF}} {spec['band']}}}}} \\\\ \\hline",
             f"\\rowcolor[HTML]{{{ROW_B}}}",
             " & ".join([cell(ROW_B, "", align="|l")] + [cell(ROW_B, f"({k + 1})") for k in range(4)]) + r" \\ \hline"]
    for fi, (feat, label) in enumerate(feats):
        for kind in ("coef", "p"):
            color = ROW_A if kind == "coef" else ROW_B
            cells = [cell(color, label if kind == "coef" else "", align="|l")]
            for k, m in enumerate(fits):
                if fi < k + 1:
                    if kind == "coef":
                        v = f"{float(m.params[feat]):.4f}$^{{{star(float(m.pvalues[feat]))}}}$" \
                            if star(float(m.pvalues[feat])) else f"{float(m.params[feat]):.4f}"
                    else:
                        v = p_str(float(m.pvalues[feat]))
                    cells.append(cell(color, v, bold=(feat == "centrality" and k == 3)))
                else:
                    cells.append(cell(color, "-"))
            lines.append(f"\\rowcolor[HTML]{{{color}}}")
            lines.append(" & ".join(cells) + r" \\ \hline")
    # const + p row
    lines.append(f"\\rowcolor[HTML]{{{ROW_A}}}")
    lines.append(" & ".join(
        [cell(ROW_A, "Const", align="|l")] +
        [cell(ROW_A, f"{float(m.params['Intercept']):.4f}$^{{***}}$") for m in fits]) + r" \\ \hline")
    lines.append(f"\\rowcolor[HTML]{{{ROW_B}}}")
    lines.append(" & ".join(
        [cell(ROW_B, "", align="|l")] +
        [cell(ROW_B, p_str(float(m.pvalues['Intercept']))) for m in fits]) + r" \\ \hline")
    # R2 / Adj R2
    for attr, lab in (("rsquared", r"R$^2$"), ("rsquared_adj", r"Adjusted R$^2$")):
        color = ROW_A if attr == "rsquared" else ROW_B
        lines.append(f"\\rowcolor[HTML]{{{color}}}")
        lines.append(" & ".join(
            [cell(color, lab, align="|l")] +
            [cell(color, f"{getattr(m, attr):.4f}", bold=(k == 3))
             for k, m in enumerate(fits)]) + r" \\ \hline")
    lines.append(r"\multicolumn{5}{c}{\footnotesize Note: $^{***}$ p<0.001, $^{**}$ p<0.01, "
                 r"$^{*}$ p<0.05. MSA fixed effects included in all columns.}\\")
    lines += [r"\end{tabular}%", "}", r"\end{table}"]
    return "\n".join(lines)


def main():
    cov = pd.read_csv(DESIGN_COV)
    dis = pd.read_csv(DESIGN_DIS)
    pools = {"COVID-19": cov,
             "Hurricane Eta": dis[dis.msa.isin(ETA)].copy(),
             "CA Wildfire": dis[dis.msa.isin(WILDFIRE)].copy()}
    pools_z = {k: zstd(v, [f for f, _ in NEST["seg"]]) for k, v in pools.items()}
    canon = pd.read_csv(CANON)
    # gate values: full-model centrality coefficient per shock x outcome (4dp)
    GATE = {(r.shock, r.outcome): round(float(r.fe_coef), 4)
            for r in canon.itertuples()}

    csv_rows = []
    all_fits = {}

    for key, spec in TABLES.items():
        feats = NEST[spec["outcome"]]
        y = "income_seg_change1" if spec["outcome"] == "seg" else "mob_change1"
        d = pools_z[spec["shock"]]
        fits = []
        for k in range(1, 5):
            cols = [f for f, _ in feats][:k]
            fits.append(smf.ols(f"{y} ~ " + " + ".join(cols) + " + C(msa)", data=d).fit())
        all_fits[key] = (feats, fits)

        gate = GATE[(spec["shock"], spec["outcome"])]
        c4 = round(float(fits[3].params["centrality"]), 4)
        assert c4 == gate, f"{key} column (4) centrality {c4} != canonical {gate}"
        assert len(d) == {"COVID-19": 660, "Hurricane Eta": 254, "CA Wildfire": 257}[spec["shock"]]

        for fi, (feat, label) in enumerate(feats):
            for k, m in enumerate(fits):
                if fi < k + 1:
                    v, p = float(m.params[feat]), float(m.pvalues[feat])
                    csv_rows.append(dict(table=key, shock=spec["shock"], outcome=spec["outcome"],
                                         column=k + 1, term=feat, coef=round(v, 4), p=p,
                                         rsq=round(float(m.rsquared), 4)))
        print(f"{key} ({spec['shock']} {spec['outcome']}): gate OK (col4 {c4}); "
              f"R2 {[round(m.rsquared, 4) for m in fits]}", flush=True)

    pd.DataFrame(csv_rows).to_csv(OUT_CSV, index=False)

    for path, keys in TEX_GROUPS:
        tex = [r"% Generated by pooled_table12.py - do not hand-edit.", ""]
        for key in keys:
            tex.append(tex_table(TABLES[key], *all_fits[key]))
            tex.append("")
        with open(path, "w") as f:
            f.write("\n".join(tex))
        print(f"saved {path}", flush=True)
    print(f"saved {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
