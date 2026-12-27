"""Error of layer 1 relative to the error of the full network (MSE_layer1 / MSE_final).

    ratio = MSE_layer1 / MSE_final

MSE_layer1 is the test error at layer 1 and MSE_final the test error of the full network (all layers), both
on the standardised target. 1 = layer 1 is already as good as the whole network, > 1 = the later layers
reduce the error further (the ratio is how many times larger layer 1's error is), < 1 = layer 1 alone is
better than the full network (later layers raise the test error).

Reads the ``summary.csv`` files written by ``*/fig_layer_error.py`` (no models are loaded; run those first).
How "error at layer l" is measured depends on the method (see the docstring of each fig_layer_error.py):
  * residual cascades (FF-RGL, FF-RCT): the cascade truncated after layer l;
  * probe methods (Adam-Base-MB32, FF-Base): a ridge probe on the activations of
    layer l alone, compared with the network's own output.

The ratio itself needs no baseline, but the cascades' layer 0 (the training-mean predictor) is used as a
data check: a method whose mean-predictor MSE on a dataset disagrees with the other cascades did not see the
same data (e.g. a synthetic fallback instead of the real UCI file) and is reported as n/a. With only two
cascades left, the reference is their average, so a disagreement marks both as n/a.

Usage (from anywhere):  python3 plots/fig_layer1_share.py
Seeds: every seed in the summaries is used.  The csv has one row per (method, dataset, seed); the heatmap and its
median row show the mean ratio over the seeds of each cell.
Output: plots/layer1_error_ratio/layer1_error_ratio.pdf (heatmap) and layer1_error_ratio.csv (all numbers)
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

PLOTS = os.path.dirname(
    os.path.abspath(__file__)
)  # this file lives in plots/, next to the summary folders
OUT_DIR = os.path.join(PLOTS, "layer1_error_ratio")

# (summary folder, method key in the csv, column label, kind); kind "probe" or "cascade"
METHODS = [
    ("layer_error_fo_basic", "forward_once", "FF-Base", "probe"),
    ("layer_error_fo_rct", "fo_rct", "FF-RCT", "cascade"),
    ("layer_error_ff_residual_goodness_landscape", "forward_forward", "FF-RGL", "cascade"),
    ("layer_error_fo_basic", "adam_mb32", "Adam-Base-MB32", "probe"),
]
# Diverging blue <-> red around ratio 1 on a log scale (dataviz palette: blue 700 / 400, neutral gray, red;
# the dark red end is not part of the palette). Cells outside [1/CLIP, CLIP] are drawn at the end colour, hatched.
CMAP = LinearSegmentedColormap.from_list(
    "red_blue_div", ["#8a1c1c", "#e34948", "#f0efec", "#3987e5", "#0d366b"]
)
CLIP = 4.0
INK, INK_SECONDARY = "#1a1a19", "#52524f"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.serif": ["cmr10", "DejaVu Serif"],
            "axes.formatter.use_mathtext": True,
            "font.size": 9,
            "pdf.fonttype": 42,
        }
    )


def load_test_curves(folder, method):
    """{(dataset, seed): [test MSE at layer 0 (or input/mean), layer 1, ..., final]} from one summary.csv.
    Summaries without a ``seed`` column are the base seed (42)."""
    curves = defaultdict(list)
    with open(os.path.join(PLOTS, folder, "summary.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] != method:
                continue
            key = (r["dataset"], int(r.get("seed") or 42))
            if "split" in r:  # cascade summaries: long format, one row per split
                if r["split"] == "test":
                    curves[key].append(float(r["mse"]))
            else:
                curves[key].append(float(r["test_mse"]))
    return curves


def mean_baselines():
    """{(dataset, seed): test MSE of the training-mean predictor}: the median over all cascade summaries."""
    per_key = defaultdict(list)
    for folder, method, _, kind in METHODS:
        if kind == "cascade":
            for key, c in load_test_curves(folder, method).items():
                per_key[key].append(c[0])
    return {key: float(np.median(v)) for key, v in per_key.items()}


def compute():
    """One row per (method, dataset, seed); the ratio is NaN where a cascade's data differs from the others'."""
    base = mean_baselines()
    rows = []
    for folder, method, label, kind in METHODS:
        for (ds, seed), c in load_test_curves(folder, method).items():
            e1, e_final = c[1], c[-1]
            same_data = kind == "probe" or np.isclose(c[0], base[(ds, seed)], atol=1e-3)
            if not same_data:
                print(
                    f"[n/a] {label} / {ds} / seed {seed}: mean-predictor MSE {c[0]:.4f} != {base[(ds, seed)]:.4f} "
                    f"of the other methods (different data)"
                )
            rows.append(
                {
                    "method": label,
                    "kind": kind,
                    "dataset": ds,
                    "seed": seed,
                    "n_layers": len(c) - (1 if kind == "cascade" else 2),
                    "mse_layer1": round(e1, 5),
                    "mse_final": round(e_final, 5),
                    "error_ratio": round(e1 / e_final, 4) if same_data else float("nan"),
                }
            )
    return rows


def seed_mean_ratio(rows) -> dict:
    """{(method, dataset): mean error_ratio over the seeds} (NaN if no seed has a valid ratio)."""
    acc = defaultdict(list)
    for r in rows:
        acc[(r["method"], r["dataset"])].append(r["error_ratio"])
    out = {}
    for key, vals in acc.items():
        ok = [v for v in vals if np.isfinite(v)]
        out[key] = float(np.mean(ok)) if ok else float("nan")
    return out


def to_unit(v: float) -> float:
    """Ratio -> [0, 1] on a log scale, 0.5 = ratio 1, clipped at 1/CLIP and CLIP."""
    return float(np.clip(np.log(v) / np.log(CLIP), -1.0, 1.0)) / 2 + 0.5


def fmt(v: float) -> str:
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def plot(rows) -> None:
    cols = [m[2] for m in METHODS]  # unique labels, used as keys
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    pretty = {d: d.replace("_", " ") for d in datasets}
    ratio = np.full((len(datasets), len(cols)), np.nan)
    seed_ratio = seed_mean_ratio(rows)
    for (m, ds), v in seed_ratio.items():
        ratio[datasets.index(ds), cols.index(m)] = v
    median = np.nanmedian(ratio, axis=0)

    gap = 0.35  # visual gap between the Adam, FO and FF families
    xs, x = [], 0.0
    for i, m in enumerate(METHODS):
        if i and m[2].split("-")[0] != METHODS[i - 1][2].split("-")[0]:
            x += gap
        xs.append(x)
        x += 1
    xs = np.array(xs)
    nrow = len(datasets)
    fig, ax = plt.subplots(figsize=(3.2 + 0.7 * len(METHODS), 0.27 * (nrow + 2) + 1.0))

    def cell(x, y, v):
        if np.isnan(v):
            ax.add_patch(
                Rectangle(
                    (x - 0.5, y - 0.5),
                    1,
                    1,
                    facecolor="#f0efec",
                    edgecolor="#fcfcfb",
                    lw=1.5,
                    zorder=1,
                )
            )
            ax.text(
                x, y, "n/a", ha="center", va="center", fontsize=7.5, color=INK_SECONDARY, zorder=3
            )
            return
        inside = 1 / CLIP <= round(v, 2) <= CLIP
        face = CMAP(to_unit(v))
        ax.add_patch(
            Rectangle(
                (x - 0.5, y - 0.5),
                1,
                1,
                facecolor=face,
                edgecolor="#fcfcfb",
                lw=1.5,
                hatch=None if inside else "////",
                zorder=1,
            )
        )
        lum = 0.299 * face[0] + 0.587 * face[1] + 0.114 * face[2]
        ax.text(
            x,
            y,
            fmt(v),
            ha="center",
            va="center",
            fontsize=7.5,
            zorder=3,
            color="#ffffff" if lum < 0.5 else INK,
            bbox=None if inside else {"boxstyle": "square,pad=0.12", "fc": face, "ec": "none"},
        )

    for i in range(nrow):
        for j in range(len(cols)):
            cell(xs[j], i, ratio[i, j])
    for j in range(len(cols)):  # median row, separated by a gap
        cell(xs[j], nrow + 0.4, median[j])
    ax.set_xlim(-0.5, xs[-1] + 0.5)
    ax.set_ylim(nrow + 0.9, -0.5)
    ax.set_xticks(xs, cols, fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(
        list(range(nrow)) + [nrow + 0.4], [pretty[d] for d in datasets] + ["median"], fontsize=7.5
    )
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    ax.set_title(
        r"Error of layer 1 relative to the full network, "
        r"$\mathrm{MSE}_{\mathrm{layer\ 1}}/\mathrm{MSE}_{\mathrm{final}}$ (test)",
        loc="left",
        fontsize=9,
        pad=24,
    )

    # colour bar (log scale, 1 in the middle) + the clipped-value encoding
    cax = fig.add_axes((0.40, 0.015, 0.26, 0.014))
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=CMAP, extent=(0, 1, 0, 1))
    cax.set_yticks([])
    ticks = [1 / CLIP, 1 / np.sqrt(CLIP), 1.0, np.sqrt(CLIP), CLIP]
    cax.set_xticks([to_unit(t) for t in ticks], [f"{t:g}" for t in ticks])
    cax.tick_params(labelsize=7, length=2)
    for s in cax.spines.values():
        s.set_visible(False)
    fig.text(
        0.385,
        0.022,
        r"layer 1 better $\leftarrow$",
        ha="right",
        va="center",
        fontsize=7.5,
        color=INK_SECONDARY,
    )
    fig.text(
        0.675,
        0.022,
        r"$\rightarrow$ final better",
        ha="left",
        va="center",
        fontsize=7.5,
        color=INK_SECONDARY,
    )
    hax = fig.add_axes((0.80, 0.011, 0.025, 0.02))
    hax.add_patch(Rectangle((0, 0), 1, 1, facecolor=CMAP(1.0), hatch="////", edgecolor="#fcfcfb"))
    hax.axis("off")
    fig.text(
        0.83,
        0.022,
        rf"outside $1/{CLIP:g}$ to ${CLIP:g}$ (colour clipped)",
        ha="left",
        va="center",
        fontsize=7.5,
        color=INK_SECONDARY,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "layer1_error_ratio.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))


def main() -> None:
    setup_style()
    rows = compute()
    path = os.path.join(OUT_DIR, "layer1_error_ratio.csv")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))
    plot(rows)


if __name__ == "__main__":
    main()
