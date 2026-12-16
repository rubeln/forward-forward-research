"""Error over layers of the Residual Distance-Aware FF regressor (train / test).

Loads the trained model ``models/<tag>_ff_distance_aware.npz`` and the standardised split
``data/<tag>_ff.npz`` written by 1_generate_ff_data.py (no training). The readout is progressive:
each layer's Ridge head is fitted on the residual left by the shallower layers, and the network's
output is the sum of all layer predictions. So the error at layer l is the MSE of that sum truncated
after layer l. Layer "mean" is the training mean (the MSE before any layer contributed), and the last
point is the network's own prediction.

Usage (from this folder):  ../.venv/bin/python fig_layer_error.py [--tag Diabetes_Progress]
Output: ../plots/layer_error_ff_res_distance_aware_neg_sampling/<tag>.pdf, collective_ff_res_distance_aware.pdf,
overlay_ff_res_distance_aware.pdf and summary.csv
"""

import argparse
import csv
import glob
import importlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

train = importlib.import_module("2_train_ff_regression")

METHOD = "ff_res_distance_aware"
TITLE = "Residual Distance-Aware FF regressor"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots", "layer_error_ff_res_distance_aware_neg_sampling")
# Okabe-Ito palette, as in the other thesis figures
BLUE = "#0072B2"
FIG_W = 6.3
COLLECTIVE_W = 7.0    # one grid for all datasets, and one overlay axis
COLLECTIVE_COLS = 3
# Dataviz categorical slots (light mode) + 6 extra hues. Fourteen series do not clear the palette
# validator's CVD / normal-vision floors, so each dataset also gets its own marker shape.
OVERLAY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
                  "#0f8b8d", "#3d5a9e", "#8a9a1b", "#9b2254", "#8e4fa8", "#b5651d"]
OVERLAY_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "8", "d"]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42,
    })


def load_trained(tag: str, in_size: int) -> train.DistanceAwareFFRegressor:
    with np.load(os.path.join(train.MODELS_DIR, f"{tag}_ff_distance_aware.npz")) as m:
        model = train.DistanceAwareFFRegressor(int(m["in_size"]), hidden=[int(h) for h in m["hidden"]],
                                               theta=float(m["theta"]))
        model.W = [m[f"W_{l}"] for l in range(len(model.hidden))]
        model.w_readout_list = [m[f"w_readout_{l}"] for l in range(len(model.hidden))]
    assert model.in_size == in_size
    return model


def run(tag: str) -> list:
    """Plot one dataset/output; return one summary row per layer (mean baseline, then layers 1..L)."""
    with np.load(os.path.join(train.DATA_DIR, f"{tag}_ff.npz")) as d:
        X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train_pos"], d["X_test"], d["y_test"]
    model = load_trained(tag, X_tr.shape[1])
    acts_tr, acts_te = model.forward_layers_readout(X_tr), model.forward_layers_readout(X_te)

    labels = ["mean"] + [f"layer {l + 1}" for l in range(len(acts_tr))]
    mean = y_tr.mean()
    prof = [(float(np.mean((y_tr - mean) ** 2)), float(np.mean((y_te - mean) ** 2)))]
    pred_tr, pred_te = np.zeros(len(X_tr)), np.zeros(len(X_te))
    for R_tr, R_te, w in zip(acts_tr, acts_te, model.w_readout_list):
        pred_tr += train._ridge_predict(R_tr, w)
        pred_te += train._ridge_predict(R_te, w)
        prof.append((float(np.mean((pred_tr - y_tr) ** 2)), float(np.mean((pred_te - y_te) ** 2))))
    assert np.allclose(pred_te, model.predict(X_te))

    print(f"\ndataset={tag}  n_train={len(X_tr)}  n_test={len(X_te)}  in_size={X_tr.shape[1]}  "
          f"hidden={model.hidden}")
    rows = []
    for lab, (tr, te) in zip(labels, prof):
        rows.append(dict(method=METHOD, dataset=tag, layer=lab, train_mse=round(tr, 5), test_mse=round(te, 5)))
        print(f"{lab:>8}: train MSE={tr:.4f}  test MSE={te:.4f}")

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    x = np.arange(len(prof))
    ax.plot(x, [p[0] for p in prof], color=BLUE, ls="-", marker="o", ms=3, label="train")
    ax.plot(x, [p[1] for p in prof], color=BLUE, ls="--", marker="s", ms=3, label="test")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("MSE (standardised target)")
    ax.set_title(f"{tag.replace('_', ' ')}: error over layers (cumulative readout; last point = network output)",
                 loc="left", fontsize=9, pad=2)
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


def short_label(lab):
    return lab.replace("layer ", "L")


def plot_overview(rows) -> None:
    """Two overviews over all datasets. Collective: one panel per dataset with its absolute MSE per layer.
    Overlay: every dataset on one axis, relative to its own training-mean error, so each curve starts at 1
    and only the slope / shape is compared (train solid, test dashed)."""
    tags = list(dict.fromkeys(r["dataset"] for r in rows))
    series = {}   # tag -> (layer labels, train MSE, test MSE)
    for tag in tags:
        drows = [r for r in rows if r["dataset"] == tag]
        series[tag] = ([r["layer"] for r in drows], np.array([r["train_mse"] for r in drows]),
                       np.array([r["test_mse"] for r in drows]))
    labels = series[tags[0]][0]
    x = np.arange(len(labels))
    os.makedirs(OUT_DIR, exist_ok=True)

    nrow = -(-len(tags) // COLLECTIVE_COLS)
    fig, axes = plt.subplots(nrow, COLLECTIVE_COLS, figsize=(COLLECTIVE_W, 1.9 * nrow + 0.5), squeeze=False)
    for ax, tag in zip(axes.flat, tags):
        _, tr, te = series[tag]
        ax.plot(x, tr, color=BLUE, ls="-", marker="o", ms=2.5, label="train")
        ax.plot(x, te, color=BLUE, ls="--", marker="s", ms=2.5, label="test")
        ax.set_yscale("log")
        ax.set_xticks(x, [short_label(l) for l in labels])
        ax.set_title(tag.replace("_", " "), fontsize=7, pad=2)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(tags):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("MSE (std. target)", fontsize=7)
    handles, hlabels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, hlabels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{TITLE}: error over layers, all datasets (mean = training mean; last point = network output)",
                 fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(OUT_DIR, f"collective_{METHOD}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))

    assert len(tags) <= len(OVERLAY_COLORS), "not enough overlay colours"
    fig, ax = plt.subplots(figsize=(COLLECTIVE_W, 3.6))
    for color, marker, tag in zip(OVERLAY_COLORS, OVERLAY_MARKERS, tags):
        _, tr, te = series[tag]
        ax.plot(x, tr / tr[0], color=color, ls="-", marker=marker, ms=3, label=tag.replace("_", " "))
        ax.plot(x, te / te[0], color=color, ls="--", marker=marker, ms=3)
    allv = np.concatenate([np.concatenate([s[1] / s[1][0], s[2] / s[2][0]]) for s in series.values()])
    ax.axhline(1.0, color="0.5", lw=0.6, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(allv.min() / 1.3, allv.max() * 1.3)
    ax.set_xticks(x, [short_label(l) for l in labels])
    ax.set_ylabel("MSE relative to training mean (mean = 1)")
    ax.set_title(f"{TITLE}: relative error over layers, all datasets (each curve starts at its mean error)",
                 loc="left", fontsize=8, pad=2)
    handles, hlabels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--")]
    hlabels += ["train", "test"]
    ax.legend(handles, hlabels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6.5)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"overlay_{METHOD}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))


def main(tag) -> None:
    setup_style()
    tags = ([tag] if tag else
            [os.path.basename(p)[: -len("_ff_distance_aware.npz")]
             for p in sorted(glob.glob(os.path.join(train.MODELS_DIR, "*_ff_distance_aware.npz")))])
    rows = [r for t in tags for r in run(t)]
    if not rows:
        raise SystemExit("no trained model found")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))
    plot_overview(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=None, help="dataset/output tag (default: all trained models)")
    args = ap.parse_args()
    main(args.tag)
