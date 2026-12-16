"""Share of the total error reduction explained by layer 1 (delta error_1 / delta error_total).

    share = (MSE_mean - MSE_layer1) / (MSE_mean - MSE_final)

MSE_mean is the training-mean predictor, MSE_layer1 the error at layer 1 and MSE_final the error of the
full network (all layers), all on the held-out test split and the standardised target. 1 = layer 1 delivers
the whole reduction (later layers add nothing), 0 = it delivers none of it, > 1 = later layers raise the
test error again (layer 1 alone is better than the full network), < 0 = layer 1 is worse than the mean.

Reads the ``summary.csv`` files written by ``*/fig_layer_error.py`` (no models are loaded; run those first).
How "error at layer l" is measured depends on the method (see the docstring of each fig_layer_error.py):
  * residual cascades (Adam / Forward-Once local cascade, RGL, residual Distance-Aware FF): the cascade
    truncated after layer l, so layer 0 is the training mean itself;
  * probe methods (Forward-Once / Adam basic, Distance-Aware FF): a ridge probe on the activations of
    layer l alone. Their summary has no mean row, so the shared per-dataset mean-predictor test MSE
    (identical for every method, same split) is taken from the cascade summaries.

A method whose mean-predictor MSE on a dataset disagrees with the other cascades did not see the same
data (e.g. a synthetic fallback instead of the real UCI file) and is reported as n/a, not as a share.

Usage (from the repo root):  .venv/bin/python fig_layer1_share.py
Output: plots/layer1_share/layer1_share.pdf (heatmap) and layer1_share.csv (all numbers)
"""

import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(ROOT, "plots")
OUT_DIR = os.path.join(PLOTS, "layer1_share")

# (summary folder, method key in the csv, column label, kind); kind "probe" or "cascade"
METHODS = [
    ("layer_error_fo_basic", "adam", "Adam", "probe"),
    ("layer_error_fo_basic", "forward_once", "Forward-Once", "probe"),
    ("layer_error_ffda", "ff_distance_aware", "DA-FF", "probe"),
    ("layer_error_adam_local_residual_cascade", "adam", "Adam cascade", "cascade"),
    ("layer_error_fo_local_residual_cascade", "forward_once", "FO cascade", "cascade"),
    ("layer_error_ff_res_distance_aware_neg_sampling", "ff_res_distance_aware", "Res. DA-FF", "cascade"),
    ("layer_error_ff_residual_goodness_landscape", "forward_forward", "RGL", "cascade"),
    ("layer_error_ff_residual_goodness_landscape_opt", "forward_forward", "RGL opt", "cascade"),
    ("layer_error_fo_progressive_residual_regression", "forward_once", "FO progr.", "cascade"),
    ("layer_error_fo_progressive_residual_regression", "adam", "Adam progr.", "cascade"),
]
# Two-line column headers for the wider cascade names
TICK_LINES = {"Adam cascade": "Adam\ncascade", "FO cascade": "FO\ncascade", "RGL opt": "RGL\nopt",
              "FO progr.": "FO\nprogr.", "Adam progr.": "Adam\nprogr."}
# One-hue sequential ramp (dataviz palette, blue 100 -> 700); text flips to white on the dark half
RAMP = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", RAMP)
INK, INK_SECONDARY = "#1a1a19", "#52524f"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
        "font.size": 9, "pdf.fonttype": 42,
    })


def load_test_curves(folder, method):
    """{dataset: [test MSE at layer 0 (or input/mean), layer 1, ..., final]} from one summary.csv."""
    curves = defaultdict(list)
    with open(os.path.join(PLOTS, folder, "summary.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] != method:
                continue
            if "split" in r:                       # cascade summaries: long format, one row per split
                if r["split"] == "test":
                    curves[r["dataset"]].append(float(r["mse"]))
            else:
                curves[r["dataset"]].append(float(r["test_mse"]))
    return curves


def mean_baselines():
    """Per-dataset test MSE of the training-mean predictor: the median over all cascade summaries."""
    per_ds = defaultdict(list)
    for folder, method, _, kind in METHODS:
        if kind == "cascade":
            for ds, c in load_test_curves(folder, method).items():
                per_ds[ds].append(c[0])
    return {ds: float(np.median(v)) for ds, v in per_ds.items()}


def compute():
    """One row per (method, dataset); share is NaN where the method's data differs from the others'."""
    base = mean_baselines()
    rows = []
    for folder, method, label, kind in METHODS:
        for ds, c in load_test_curves(folder, method).items():
            e1, e_final = c[1], c[-1]
            e_mean = c[0] if kind == "cascade" else base[ds]
            same_data = np.isclose(e_mean, base[ds], atol=1e-3)   # cascades carry their own layer-0 error
            if not same_data:
                print(f"[n/a] {label} / {ds}: mean-predictor MSE {e_mean:.4f} != {base[ds]:.4f} of the other methods "
                      f"(different data)")
            share = (e_mean - e1) / (e_mean - e_final) if same_data else float("nan")
            assert not same_data or e_mean > e_final, (folder, ds)
            rows.append(dict(method=label, kind=kind, dataset=ds,
                             n_layers=len(c) - (1 if kind == "cascade" else 2),
                             mse_mean=round(e_mean, 5), mse_layer1=round(e1, 5), mse_final=round(e_final, 5),
                             share=round(share, 4)))
    return rows


def plot(rows) -> None:
    cols = [m[2] for m in METHODS]   # unique labels, used as keys
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    pretty = {d: d.replace("_", " ") for d in datasets}
    share = np.full((len(datasets), len(cols)), np.nan)
    for r in rows:
        share[datasets.index(r["dataset"]), cols.index(r["method"])] = r["share"]
    median = np.nanmedian(share, axis=0)

    gap = 0.35      # visual gap between the probe block and the cascade block
    n_probe = sum(m[3] == "probe" for m in METHODS)
    xs = np.array([i + (gap if i >= n_probe else 0) for i in range(len(cols))])
    nrow = len(datasets)
    fig, ax = plt.subplots(figsize=(3.2 + 0.5 * len(METHODS), 0.27 * (nrow + 2) + 1.0))

    def cell(x, y, v):
        if np.isnan(v):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="#f0efec", edgecolor="#fcfcfb", lw=1.5, zorder=1))
            ax.text(x, y, "n/a", ha="center", va="center", fontsize=7.5, color=INK_SECONDARY, zorder=3)
            return
        inside = 0 <= round(v, 2) <= 1
        face = CMAP(float(min(max(v, 0), 1)))
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor="#fcfcfb", lw=1.5,
                               hatch=None if inside else "////", zorder=1))
        lum = 0.299 * face[0] + 0.587 * face[1] + 0.114 * face[2]
        ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=7.5, zorder=3, color="#ffffff" if lum < 0.5 else INK,
                bbox=None if inside else dict(boxstyle="square,pad=0.12", fc=face, ec="none"))

    for i in range(nrow):
        for j in range(len(cols)):
            cell(xs[j], i, share[i, j])
    for j in range(len(cols)):          # median row, separated by a gap
        cell(xs[j], nrow + 0.4, median[j])
    ax.set_xlim(-0.5, xs[-1] + 0.5)
    ax.set_ylim(nrow + 0.9, -0.5)
    ax.set_xticks(xs, [TICK_LINES.get(c, c) for c in cols], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(list(range(nrow)) + [nrow + 0.4], [pretty[d] for d in datasets] + ["median"], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    # block captions under the matrix
    pc, cc = xs[:n_probe].mean(), xs[n_probe:].mean()
    ax.text(pc, nrow + 1.0, "linear probe on layer $l$", ha="center", va="top", fontsize=7.5, color=INK_SECONDARY)
    ax.text(cc, nrow + 1.0, "residual cascade truncated at $l$", ha="center", va="top", fontsize=7.5, color=INK_SECONDARY)
    ax.set_title(r"Share of the total error reduction explained by layer 1, "
                 r"$\Delta\mathrm{error}_1/\Delta\mathrm{error}_{\mathrm{total}}$ (test MSE)",
                 loc="left", fontsize=9, pad=24)

    # colour bar + the out-of-range encoding
    cax = fig.add_axes((0.62, 0.015, 0.22, 0.014))
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=CMAP, extent=(0, 1, 0, 1))
    cax.set_yticks([])
    cax.set_xticks([0, 0.5, 1])
    cax.tick_params(labelsize=7, length=2)
    for s in cax.spines.values():
        s.set_visible(False)
    fig.text(0.60, 0.022, "share", ha="right", va="center", fontsize=7.5, color=INK_SECONDARY)
    hax = fig.add_axes((0.86, 0.011, 0.025, 0.02))
    hax.add_patch(Rectangle((0, 0), 1, 1, facecolor=CMAP(1.0), hatch="////", edgecolor="#fcfcfb"))
    hax.axis("off")
    fig.text(0.89, 0.022, r"$>1$: later layers raise the error", ha="left", va="center", fontsize=7.5, color=INK_SECONDARY)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "layer1_share.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))


def main() -> None:
    setup_style()
    rows = compute()
    path = os.path.join(OUT_DIR, "layer1_share.csv")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))
    plot(rows)


if __name__ == "__main__":
    main()
