"""Effective rank per layer and MSE^(1)/MSE^(L) for all training methods (thesis Section 4.2, Table tab:exp-spectrum).

Reads only existing outputs, no training:
  - spectra:  plots/spectrum_ffda, plots/spectrum_ff_res_distance_aware_neg_sampling,
              plots/spectrum_fo_basic (forward_once and adam rows, trained state),
              plots/ff_residual_goodness_landscape/fig_rgl_spectrum_summary.csv
  - ratios:   plots/layer1_error_ratio/layer1_error_ratio.csv (error_ratio = MSE^(1)/MSE^(L), test split)

Effective rank: medians over the datasets that have spectra for every method in the figure (the
convention of the table). Ratio: one point per target, medians and geometric means printed.
The table values are printed next to the recomputed medians as a consistency check.

Output: plots/depth_collapse/depth_collapse.pdf, effective_rank_medians.csv, error_ratio_summary.csv

Usage (from the project root):  python fig_depth_collapse.py
"""

import csv
import collections
import math
import os
import random
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PLOTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
OUT_DIR = os.path.join(PLOTS, "depth_collapse")

SPECTRA = {
    # method label: (csv, value of the "method" column or None if the file has none)
    "FF-Base": (os.path.join(PLOTS, "spectrum_ffda", "summary.csv"), "ff_distance_aware"),
    "FF-ResDA": (os.path.join(PLOTS, "spectrum_ff_res_distance_aware_neg_sampling", "summary.csv"),
                 "ff_res_distance_aware"),
    "FF-RGL": (os.path.join(PLOTS, "ff_residual_goodness_landscape", "fig_rgl_spectrum_summary.csv"), None),
    "FO-Base": (os.path.join(PLOTS, "spectrum_fo_basic", "summary.csv"), "forward_once"),
    "Adam-Base": (os.path.join(PLOTS, "spectrum_fo_basic", "summary.csv"), "adam"),
}
RATIO_CSV = os.path.join(PLOTS, "layer1_error_ratio", "layer1_error_ratio.csv")
RATIO_ORDER = ["Adam-Base", "Adam-ResC", "Adam-ResC+", "FO-Base", "FO-ResC", "FO-ResC+",
               "FF-Base", "FF-ResDA", "FF-RGL", "FF-RGL+"]

# Values printed in Table tab:exp-spectrum of the thesis, for comparison only.
TABLE_RANK = {"FF-Base": (16.8, 11.7, 6.4), "FF-ResDA": (10.6, 6.3, 4.9), "FF-RGL": (7.4, 9.3, 7.8)}

# Okabe-Ito palette, as in fig_spectrum.py
BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "0.45"
FAMILY_COLOR = {"FF": BLUE, "FO": ORANGE, "Adam": GREEN}
RANK_STYLE = {
    "FF-Base": dict(color=BLUE, ls="-", marker="o"),
    "FF-ResDA": dict(color=ORANGE, ls="-", marker="s"),
    "FF-RGL": dict(color=GREEN, ls="-", marker="^"),
    "FO-Base": dict(color=PINK, ls="--", marker="D"),
    "Adam-Base": dict(color=GREY, ls=":", marker="v"),
}


def load_spectrum(path, method):
    """{dataset: {layer: effective_rank}} of the trained state."""
    out = collections.defaultdict(dict)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if method is not None and r["method"] != method:
                continue
            if r.get("state", "trained") != "trained":
                continue
            out[r["dataset"]][int(r["layer"])] = float(r["effective_rank"])
    return out


def load_ratios():
    """{method: [(dataset, kind, error_ratio)]}"""
    out = collections.defaultdict(list)
    with open(RATIO_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out[r["method"]].append((r["dataset"], r["kind"], float(r["error_ratio"])))
    return out


def rank_medians(spectra):
    """Medians over the datasets that have all three layers for every method (table convention)."""
    common = set.intersection(*[set(d for d in s if set(s[d]) >= {1, 2, 3}) for s in spectra.values()])
    medians = {m: [st.median([spectra[m][d][L] for d in common]) for L in (1, 2, 3)] for m in spectra}
    return sorted(common), medians


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    spectra = {m: load_spectrum(p, f) for m, (p, f) in SPECTRA.items()}
    common, med = rank_medians(spectra)
    print(f"effective rank: medians over {len(common)} datasets with spectra for all methods")
    for m in SPECTRA:
        ref = TABLE_RANK.get(m)
        ref_s = f"   table: {ref[0]}/{ref[1]}/{ref[2]}" if ref else ""
        print(f"  {m:10s} L1={med[m][0]:6.2f} L2={med[m][1]:6.2f} L3={med[m][2]:6.2f}"
              f"   L3/L1={med[m][2] / med[m][0]:.2f}{ref_s}")

    with open(os.path.join(OUT_DIR, "effective_rank_medians.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "layer", "median_effective_rank", "n_datasets"])
        for m in SPECTRA:
            for L in (1, 2, 3):
                w.writerow([m, L, round(med[m][L - 1], 3), len(common)])

    ratios = load_ratios()
    print("\nMSE^(1)/MSE^(L) on the test split, one value per target:")
    summary = []
    for m in RATIO_ORDER:
        vals = [v for _, _, v in ratios[m]]
        geo = math.exp(st.mean(math.log(v) for v in vals))
        row = dict(method=m, n=len(vals), median=round(st.median(vals), 3), geo_mean=round(geo, 3),
                   n_above_1_5=sum(v > 1.5 for v in vals), n_below_1=sum(v < 1 for v in vals))
        summary.append(row)
        print(f"  {m:10s} n={row['n']} median={row['median']:.3f} geo={row['geo_mean']:.3f} "
              f">1.5: {row['n_above_1_5']}  <1: {row['n_below_1']}")
    with open(os.path.join(OUT_DIR, "error_ratio_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # ---- figure ----
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.grid": True, "grid.alpha": 0.25,
                         "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.2,
                         "pdf.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.0), gridspec_kw=dict(width_ratios=[1, 1.5]))

    for m in SPECTRA:
        ax1.plot([1, 2, 3], med[m], label=m, markersize=4, **RANK_STYLE[m])
    ax1.set_xticks([1, 2, 3])
    ax1.set_xlabel("hidden layer $L$")
    ax1.set_ylabel("effective rank (median)")
    ax1.set_ylim(0, None)
    ax1.set_title(f"(a) effective rank, {len(common)} datasets", loc="left", fontsize=9, pad=2)
    ax1.legend(frameon=False, loc="lower left")

    rng = random.Random(0)
    for i, m in enumerate(RATIO_ORDER):
        fam = m.split("-")[0]
        vals = [v for _, _, v in ratios[m]]
        xs = [i + rng.uniform(-0.18, 0.18) for _ in vals]
        ax2.scatter(xs, vals, s=8, color=FAMILY_COLOR[fam], alpha=0.7, linewidths=0)
        ax2.plot([i - 0.3, i + 0.3], [st.median(vals)] * 2, color="k", lw=1.4)
    ax2.axhline(1.0, color="0.3", lw=0.8, ls="--")
    ax2.set_yscale("log")
    ax2.set_ylim(0.01, 20)
    ax2.set_xticks(range(len(RATIO_ORDER)))
    ax2.set_xticklabels(RATIO_ORDER, rotation=45, ha="right", fontsize=7)
    ax2.set_ylabel("$\\mathrm{MSE}^{(1)}/\\mathrm{MSE}^{(L)}$ (unitless)")
    ax2.set_title("(b) error ratio, one point per target; bar = median", loc="left", fontsize=9, pad=2)
    ax2.grid(axis="x", visible=False)
    handles = [Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAMILY_COLOR.items()]
    ax2.legend(handles=handles, frameon=False, loc="upper left", fontsize=7)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "depth_collapse.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("\nsaved", os.path.normpath(path))


if __name__ == "__main__":
    main()
