"""Error over layers of FO-RCT (train / test).

Loads the checkpoints ``trained_models/<tag>_forward_once[_s<seed>].pkl`` and the seeded split of ``data.py`` of
each seed (no training). Every seed that has a checkpoint is processed: seed 42 (SEED) keeps the legacy file
names, every other seed writes its figures with an extra ``_s<seed>`` suffix before the extension and adds its
rows to summary.csv (column ``seed``, first column).  The readout is a residual cascade: every layer has its own linear head on its normalised activity,
fitted on the residual left by the shallower layers, and the network's output is the sum of all layers'
predictions.  So the error at layer l is the MSE of that sum truncated after layer l.  Layer "mean" is the
training mean (the MSE before any layer contributed), and the last point is the network's own prediction.

Usage (from this folder):  python3 fig_layer_error.py [--datasets Diabetes,Airfoil]
Output: ../plots/layer_error_fo_rct/<tag>[_s<seed>].pdf, collective_fo_rct[_s<seed>].pdf,
overlay_fo_rct[_s<seed>].pdf and summary.csv.  Datasets without a checkpoint are skipped.
"""

import argparse
import csv
import os
import pickle
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)  # data.py and model.py (needed for unpickling)
import model as _model  # noqa: E402,F401  - required so pickle can resolve the model class
from data import DATASETS, SEED, iter_outputs, seed_suffix, split_and_scale, uji_test  # noqa: E402

MODELS_DIR = os.path.join(PROJECT, "trained_models")
MODE = "forward_once"
METHOD = "fo_rct"  # method key of the summary.csv read by fig_layer1_share.py
TITLE = "FF-RCT"
OUT_DIR = os.path.join(os.path.dirname(PROJECT), "plots", "layer_error_fo_rct")
# Okabe-Ito palette, as in the other thesis figures
BLUE = "#0072B2"
FIG_W = 6.3
COLLECTIVE_W = 7.0  # one grid for all datasets, and one overlay axis
COLLECTIVE_COLS = 3
# Dataviz categorical slots (light mode) + 6 extra hues. Fourteen series do not clear the palette
# validator's CVD / normal-vision floors, so each dataset also gets its own marker shape.
OVERLAY_COLORS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
    "#0f8b8d",
    "#3d5a9e",
    "#8a9a1b",
    "#9b2254",
    "#8e4fa8",
    "#b5651d",
]
OVERLAY_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "8", "d"]
# Every font size of this figure (titles, labels, ticks, legends) is multiplied by FONT_SCALE.
FONT_SCALE = 1.3
_RC_FONT_KEYS = ("font.size", "axes.labelsize", "legend.fontsize", "xtick.labelsize", "ytick.labelsize")


def fs(size: float) -> float:
    """A font size of this figure, scaled by FONT_SCALE."""
    return size * FONT_SCALE


def scale_fonts() -> None:
    """Scale the rc font sizes by FONT_SCALE; call after setup_style()."""
    plt.rcParams.update({k: plt.rcParams[k] * FONT_SCALE for k in _RC_FONT_KEYS})


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.serif": ["cmr10", "DejaVu Serif"],
            "axes.formatter.use_mathtext": True,
            "font.size": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
        }
    )


def checkpoint_seeds(tag: str) -> list:
    """Seeds with a checkpoint ``trained_models/<tag>_forward_once[_s<seed>].pkl``; the legacy name is SEED."""
    if not os.path.isdir(MODELS_DIR):
        return []
    pat = re.compile(rf"{re.escape(tag)}_{MODE}(?:_s(\d+))?\.pkl")
    seeds = set()
    for name in os.listdir(MODELS_DIR):
        m = pat.fullmatch(name)
        if m:
            seeds.add(int(m.group(1)) if m.group(1) else SEED)
    return sorted(seeds)


def load_checkpoint(tag: str, seed: int):
    path = os.path.join(MODELS_DIR, f"{tag}_{MODE}{seed_suffix(seed)}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)["model"]


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output for every seed with a checkpoint; one summary row per (seed, layer)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    seeds = checkpoint_seeds(tag)
    if not seeds:
        print(f"[skip] {tag}: no checkpoint {MODELS_DIR}/{tag}_{MODE}[_s<seed>].pkl")
        return []
    print(f"[seeds] {tag}: {seeds}")
    rows = []
    for seed in seeds:
        rows += run_seed(dname, oname, X_all, y_all, seed)
    return rows


def run_seed(dname, oname, X_all, y_all, seed) -> list:
    """Plot one dataset/output of one seed; return one summary row per layer (mean baseline, then layers 1..L)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    net = load_checkpoint(tag, seed)
    if net is None:
        print(f"[skip] {tag} seed {seed}: no checkpoint {MODELS_DIR}/{tag}_{MODE}{seed_suffix(seed)}.pkl")
        return []
    X_tr, y_tr, X_te, y_te = split_and_scale(X_all, y_all, seed, test=uji_test(dname, oname))[:4]

    labels = ["mean"] + [f"layer {layer + 1}" for layer in range(net.nh)]
    mean = y_tr.mean()
    prof = [(float(np.mean((y_tr - mean) ** 2)), float(np.mean((y_te - mean) ** 2)))]
    pred_tr, pred_te = np.zeros(len(X_tr)), np.zeros(len(X_te))
    for p_tr, p_te in zip(net.layer_predictions(X_tr), net.layer_predictions(X_te), strict=False):
        pred_tr, pred_te = pred_tr + p_tr, pred_te + p_te
        prof.append((float(np.mean((pred_tr - y_tr) ** 2)), float(np.mean((pred_te - y_te) ** 2))))
    assert np.allclose(pred_te, net.predict(X_te))

    print(
        f"\ndataset={tag}  seed={seed}  n_train={len(X_tr)}  n_test={len(X_te)}  in_size={X_tr.shape[1]}  "
        f"hidden={net.hidden}"
    )
    rows = []
    for lab, (tr, te) in zip(labels, prof, strict=False):
        rows.append(
            {
                "seed": seed,
                "method": METHOD,
                "dataset": tag,
                "layer": lab,
                "train_mse": round(tr, 5),
                "test_mse": round(te, 5),
            }
        )
        print(f"{lab:>8}: train MSE={tr:.4f}  test MSE={te:.4f}")

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    x = np.arange(len(prof))
    ax.plot(x, [p[0] for p in prof], color=BLUE, ls="-", marker="o", ms=3, label="train")
    ax.plot(x, [p[1] for p in prof], color=BLUE, ls="--", marker="s", ms=3, label="test")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("MSE (standardised target; UJI: [0, 1])")
    ax.set_title(
        f"{tag.replace('_', ' ')}: error over layers (cumulative readout; last point = network output)",
        loc="left",
        fontsize=fs(9),
        pad=2,
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


def short_label(lab):
    return lab.replace("layer ", "L")


def plot_overview(rows) -> None:
    """Per seed: see plot_overview_seed."""
    for seed in dict.fromkeys(r["seed"] for r in rows):
        plot_overview_seed([r for r in rows if r["seed"] == seed], seed)


def plot_overview_seed(rows, seed) -> None:
    """Two overviews over all datasets. Collective: one panel per dataset with its absolute MSE per layer.
    Overlay: every dataset on one axis, relative to its own training-mean error, so each curve starts at 1
    and only the slope / shape is compared (train solid, test dashed)."""
    tags = list(dict.fromkeys(r["dataset"] for r in rows))
    series = {}  # tag -> (layer labels, train MSE, test MSE)
    for tag in tags:
        drows = [r for r in rows if r["dataset"] == tag]
        series[tag] = (
            [r["layer"] for r in drows],
            np.array([r["train_mse"] for r in drows]),
            np.array([r["test_mse"] for r in drows]),
        )
    labels = series[tags[0]][0]
    x = np.arange(len(labels))
    os.makedirs(OUT_DIR, exist_ok=True)

    nrow = -(-len(tags) // COLLECTIVE_COLS)
    fig, axes = plt.subplots(
        nrow, COLLECTIVE_COLS, figsize=(COLLECTIVE_W, 1.9 * nrow + 0.5), squeeze=False
    )
    for ax, tag in zip(axes.flat, tags, strict=False):
        _, tr, te = series[tag]
        ax.plot(x, tr, color=BLUE, ls="-", marker="o", ms=2.5, label="train")
        ax.plot(x, te, color=BLUE, ls="--", marker="s", ms=2.5, label="test")
        ax.set_yscale("log")
        ax.set_xticks(x, [short_label(layer) for layer in labels])
        ax.set_title(tag.replace("_", " "), fontsize=fs(7), pad=2)
        ax.tick_params(labelsize=fs(6))
    for ax in axes.flat[len(tags) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("MSE (std. target)", fontsize=fs(7))
    handles, hlabels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, hlabels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0)
    )
    fig.suptitle(
        f"{TITLE}: error over layers, all datasets (mean = training mean; last point = network output)",
        fontsize=fs(9),
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(OUT_DIR, f"collective_{METHOD}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))

    assert len(tags) <= len(OVERLAY_COLORS), "not enough overlay colours"
    fig, ax = plt.subplots(figsize=(COLLECTIVE_W, 3.6))
    for color, marker, tag in zip(OVERLAY_COLORS, OVERLAY_MARKERS, tags, strict=False):
        _, tr, te = series[tag]
        ax.plot(
            x, tr / tr[0], color=color, ls="-", marker=marker, ms=3, label=tag.replace("_", " ")
        )
        ax.plot(x, te / te[0], color=color, ls="--", marker=marker, ms=3)
    allv = np.concatenate(
        [np.concatenate([s[1] / s[1][0], s[2] / s[2][0]]) for s in series.values()]
    )
    ax.axhline(1.0, color="0.5", lw=0.6, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(allv.min() / 1.3, allv.max() * 1.3)
    ax.set_xticks(x, [short_label(layer) for layer in labels])
    ax.set_ylabel("MSE relative to training mean (mean = 1)")
    ax.set_title(
        f"{TITLE}: relative error over layers, all datasets (each curve starts at its mean error)",
        loc="left",
        fontsize=fs(8),
        pad=2,
    )
    handles, hlabels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--")]
    hlabels += ["train", "test"]
    ax.legend(
        handles, hlabels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=fs(6.5)
    )
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"overlay_{METHOD}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))


def main(wanted) -> None:
    setup_style()
    scale_fonts()
    rows = []
    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            rows += run(dname, oname, X, y)
    if not rows:
        raise SystemExit("nothing plotted: no matching dataset with checkpoints")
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
    ap.add_argument(
        "--datasets", type=str, default=None, help="comma-separated dataset names (default: all)"
    )
    args = ap.parse_args()
    main({d.strip() for d in args.datasets.split(",")} if args.datasets else None)
