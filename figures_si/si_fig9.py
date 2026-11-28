#!/usr/bin/env python
"""Supplementary Figure 9: CBG-reweighted vs original eigenvector centrality,
per metro (18 MSA-shock networks; log-log; Pearson r annotated per panel).

Data: data/fig_data/reweight_centrality.csv,
      data/sector_tables/{covid,disaster}_sector_design.csv (original centrality)
Output: output/r1_1_reweight_scatter.pdf
Run from the package root:  python3 figures_si/si_fig9.py
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DATA = os.path.join(PKG, "data", "fig_data")
SEC_TABLES = os.path.join(PKG, "data", "sector_tables")
OUTDIR = os.path.join(PKG, "output")


def main():
    rw = pd.read_csv(os.path.join(FIG_DATA, "reweight_centrality.csv"))
    cov = pd.read_csv(os.path.join(SEC_TABLES, "covid_sector_design.csv"),
                      usecols=["msa", "cat", "centrality"])
    dis = pd.read_csv(os.path.join(SEC_TABLES, "disaster_sector_design.csv"),
                      usecols=["msa", "cat", "centrality"])
    canon = pd.concat([cov, dis], ignore_index=True)

    df = rw.merge(canon, on=["msa", "cat"], how="inner").dropna()
    assert len(df) == len(rw), f"merge lost rows: {len(rw)} -> {len(df)}"

    COVID = sorted(df[~df["msa"].str.contains("_")]["msa"].unique())
    DIS = sorted(df[df["msa"].str.contains("_")]["msa"].unique())
    MSAS = COVID + DIS

    NCOL = 5
    NROW = int(np.ceil(len(MSAS) / NCOL))
    fig, axes = plt.subplots(NROW, NCOL, figsize=(15, 2.75 * NROW + 1.2))
    rs = {}
    for ax, msa in zip(axes.ravel(), MSAS):
        g = df[df["msa"] == msa]
        r = g["centrality"].corr(g["centrality_rw"])
        rs[msa] = r
        ax.scatter(g["centrality"], g["centrality_rw"], s=7, alpha=0.55,
                   color="#2166ac", edgecolors="none")
        lo = min(g["centrality"].min(), g["centrality_rw"].min())
        hi = max(g["centrality"].max(), g["centrality_rw"].max())
        ax.plot([lo, hi], [lo, hi], color="black", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        lo = max(lo, 1e-6)
        pad = (hi - lo) * 0.08
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)

        def nice_ticks(a, b, n=4):
            step = (b - a) / (n - 1)
            mag = 10 ** np.floor(np.log10(step))
            for m in (1, 2, 2.5, 5, 10):
                if step <= m * mag:
                    step = m * mag
                    break
            start = np.ceil(a / step - 1e-9) * step
            return np.arange(start, b + 0.5 * step, step)

        fmt_dec = plt.FuncFormatter(
            lambda x, _: f"{x:.2f}" if 0.01 < x < 1 else f"{x:g}")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(plt.FixedLocator(nice_ticks(lo, hi)))
            axis.set_minor_locator(plt.NullLocator())
            axis.set_major_formatter(fmt_dec)
        ETA_FIPS = {"15980", "33100", "35840", "45300"}
        name = re.sub(r"(?<!^)(?=[A-Z])", " ", msa.split("_")[0])
        if "_" in msa:
            fips = msa.split("_")[1]
            shock = "Eta" if fips in ETA_FIPS else "Wildfire"
            title = f"{name} ({shock})"
        else:
            title = f"{name} (COVID-19)"
        ax.set_title(title, fontsize=11)
        ax.text(0.97, 0.04, f"r = {r:.2f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=10)
        ax.tick_params(labelsize=8.5)
    for ax in axes.ravel()[len(MSAS):]:
        ax.axis("off")
    fig.supxlabel("Original eigenvector centrality (log scale)", fontsize=13)
    fig.supylabel("CBG-reweighted eigenvector centrality (log scale)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "r1_1_reweight_scatter.pdf")
    fig.savefig(out)
    print(f"saved {out}")

    rr = pd.Series(rs)
    print(f"Pearson r per metro: min={rr.min():.3f} ({rr.idxmin()}), "
          f"max={rr.max():.3f} ({rr.idxmax()}), median={rr.median():.3f}")
    print(rr.round(3).to_string())


if __name__ == "__main__":
    main()
