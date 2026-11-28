#!/usr/bin/env python
"""
Per-MSA regression summary: for each of the 18 MSA x shock combinations
(COVID-19 x10, Hurricane Eta x4, CA Wildfire x4) and each outcome
(segregation increase / mobility reduction), one OLS regression with the same
Model-4 specification as the pooled tables (tables/pooled_regressions.py):

    y ~ own pre-shock level + other pre-shock feature + bridge index + centrality

- Same sector-level samples as the pooled models
  (data/sector_tables/{covid,disaster}_sector_design.csv).
- Predictors are z-standardized ONCE within each shock's pooled sample;
  y stays in raw units. Per-MSA beta_centrality is therefore on the same
  scale as the pooled centrality coefficient.
- No MSA fixed effects (one MSA per regression). Classic OLS SE, two-sided t.
- Stars: *** p<0.001, ** p<0.01, * p<0.05.

Outputs (output/tables/): per_msa_regressions.csv (36 rows),
per_msa_regressions.tex, and printed summary counts.
Checks (asserted): per-shock n_sectors sums to the pooled n (660/254/257);
the 18 combos match the MSA-list table.
"""
import os
import sys

import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DME = os.path.join(PKG, "data", "sector_tables")
sys.path.insert(0, HERE)
import pooled_regressions as pt  # noqa: E402  (WILDFIRE/ETA lists, zstd, NEST)

PRED = [f for f, _ in pt.NEST["seg"]]
CANON_N = {"COVID-19": 660, "Hurricane Eta": 254, "CA Wildfire": 257}

OUTDIR = os.path.join(PKG, "output", "tables")
os.makedirs(OUTDIR, exist_ok=True)
OUT_CSV = os.path.join(OUTDIR, "per_msa_regressions.csv")


def stars(p):
    return "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))


def main():
    cov = pd.read_csv(os.path.join(DME, "covid_sector_design.csv"))
    dis = pd.read_csv(os.path.join(DME, "disaster_sector_design.csv"))
    cov["shock"] = "COVID-19"
    eta = dis[dis.msa.isin(pt.ETA)].assign(shock="Hurricane Eta")
    wf = dis[dis.msa.isin(pt.WILDFIRE)].assign(shock="CA Wildfire")
    pools = {"COVID-19": cov, "Hurricane Eta": eta, "CA Wildfire": wf}
    # 18 combos = SI Table 1 list
    expect_n = {"COVID-19": 10, "Hurricane Eta": 4, "CA Wildfire": 4}
    for k, df in pools.items():
        assert df["msa"].nunique() == expect_n[k], (k, df["msa"].nunique())

    rows = []
    for shock, df in pools.items():
        dz = pt.zstd(df, PRED)  # z-standardize predictors within the pooled shock
        assert len(dz) == CANON_N[shock], (shock, len(dz))
        for msa, g in dz.groupby("msa"):
            for outcome, y in [("seg", "income_seg_change1"), ("mob", "mob_change1")]:
                f = smf.ols(f"{y} ~ " + " + ".join(PRED), data=g).fit()
                rows.append(dict(
                    shock=shock, msa=msa, outcome=outcome,
                    n_sectors=int(f.nobs),
                    beta_centrality=round(float(f.params["centrality"]), 4),
                    se=round(float(f.bse["centrality"]), 4),
                    p_value=float(f.pvalues["centrality"]),
                    stars=stars(float(f.pvalues["centrality"])),
                    r2_model4=round(float(f.rsquared), 4)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"saved {OUT_CSV} ({len(out)} rows)")

    # ---- LaTeX version (per-MSA table; content-named, see README mapping) ----
    DISP = {"NewYork": "New York", "LosAngeles": "Los Angeles",
            "Miami_33100": "Miami", "Tampa_45300": "Tampa",
            "CapeCoral_15980": "Cape Coral", "Sarasota_35840": "Sarasota",
            "LosAngeles_31080": "Los Angeles", "Oxnard_37100": "Oxnard",
            "SanFrancisco_41860": "San Francisco", "Sacramento_40900": "Sacramento"}
    SHOCK_DISP = {"CA Wildfire": "California wildfire"}

    def cell3(r):
        s_ = f"{r.beta_centrality:.3f}"
        return f"{s_}$^{{{r.stars}}}$" if isinstance(r.stars, str) and r.stars else s_

    lines = ["\\begin{table}[ht]", "\\centering",
             "\\caption{Centrality coefficients from separate regressions for each MSA. "
             "Each regression uses the specification of Model 4 without MSA fixed effects, "
             "with input features standardized on the pooled sample of each shock. "
             "Entries are standardized centrality coefficients.}",
             "\\label{tab:si_per_msa}",
             "\\begin{tabular}{llcc}", "\\hline",
             " & & \\multicolumn{2}{c}{Standardized centrality coefficient} \\\\ \\cline{3-4}",
             "Shock & MSA & Segregation increase & Mobility reduction \\\\ \\hline"]
    for shock in ["COVID-19", "Hurricane Eta", "CA Wildfire"]:
        msas = out[out.shock == shock]["msa"].unique()
        for i, msa in enumerate(msas):
            seg = out[(out.shock == shock) & (out.msa == msa) & (out.outcome == "seg")].iloc[0]
            mob = out[(out.shock == shock) & (out.msa == msa) & (out.outcome == "mob")].iloc[0]
            shock_cell = (f"\\multirow{{{len(msas)}}}{{*}}{{{SHOCK_DISP.get(shock, shock)}}}"
                          if i == 0 else "")
            lines.append(f"{shock_cell} & {DISP.get(msa, msa)} & {cell3(seg)} & {cell3(mob)} \\\\")
    lines += ["\\hline",
              "\\multicolumn{4}{l}{$^{***}$ p<0.001, $^{**}$ p<0.01, $^{*}$ p<0.05.}",
              "\\end{tabular}", "\\end{table}"]
    out_tex = os.path.join(OUTDIR, "per_msa_regressions.tex")
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {out_tex}")

    # per-shock n check vs pooled
    sums = out.groupby("shock")["n_sectors"].sum() // 2  # two outcomes per combo
    for shock, n in CANON_N.items():
        assert int(sums[shock]) == n, (shock, sums[shock], n)
    print("n check OK:", dict(sums))

    print("\n===== summary counts =====")
    print(f"{'shock':14s} {'outcome':4s} {'beta<0':>7s} {'<0 & p<.05':>10s} {'>0 & p<.05':>10s}")
    def block(g, label, outcome):
        neg = int((g.beta_centrality < 0).sum())
        neg_sig = int(((g.beta_centrality < 0) & (g.p_value < 0.05)).sum())
        pos_sig = int(((g.beta_centrality > 0) & (g.p_value < 0.05)).sum())
        print(f"{label:14s} {outcome:4s} {neg:>7d} {neg_sig:>10d} {pos_sig:>10d}")
        return neg, neg_sig, pos_sig
    tot = [0, 0, 0]
    for shock in CANON_N:
        for outcome in ["seg", "mob"]:
            r = block(out[(out.shock == shock) & (out.outcome == outcome)], shock, outcome)
            tot = [a + b for a, b in zip(tot, r)]
    print(f"{'TOTAL':14s} {'all':4s} {tot[0]:>7d} {tot[1]:>10d} {tot[2]:>10d}")
    pos = out[(out.beta_centrality > 0) & (out.p_value < 0.05)]
    if len(pos):
        print("\npositive & significant combos:")
        print(pos[["shock", "msa", "outcome", "beta_centrality", "p_value"]].to_string(index=False))
    else:
        print("\nno positive & significant combo.")


if __name__ == "__main__":
    main()
