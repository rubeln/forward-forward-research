"""Error over layers for the Adam-MB32 and Forward-Once regressors of fo_basic.

Loads the trained checkpoints ``trained_models/<dname>_<oname>_{adam_mb32,forward_once}[_s<seed>].pkl`` (no
training) and forwards the standardised train / test split of each seed (the seeded 80/20 split and
standardisation of that seed, as in training). Every seed that has a checkpoint of a method is processed:
seed 42 (SEED) keeps the legacy file names, every other seed writes its figures with an extra ``_s<seed>``
suffix before the extension and adds its rows to summary.csv (column ``seed``, first column). The
network has no prediction head on its hidden layers, so the error at depth l is measured with a
linear probe: a ridge regression fitted on the training split from the (post-ReLU) activations of
layer l to the standardised target, then evaluated on the train and the test split. The last point
is the network's own output.

x-axis: input (probe on the raw standardised features), hidden layer
1..L, network output. y-axis: MSE on the standardised targets (log scale). Solid = train,
dashed = test. A drop from one layer to the next means the layer made the target more linearly
decodable; a flat or rising curve means it did not.

Usage (from this folder):  ../.venv/bin/python fig_layer_error.py [--datasets Diabetes,Airfoil]
Output: ../plots/layer_error_fo_basic/<dname>_<oname>_<method>[_s<seed>].pdf, collective_<method>[_s<seed>].pdf,
overlay_<method>[_s<seed>].pdf and summary.csv (one row per seed / method / layer). Every method gets its own
figures; methods are never drawn on the same axes.
Datasets without a checkpoint of a method in trained_models/ skip that method.
"""

import argparse
import csv
import os
import pickle
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# The checkpoints were pickled from a script run as __main__, so pickle resolves the classes from
# this module's globals (predict.py and fig_spectrum.py rely on the same mechanism).
from forward_once_regression_multiple import (
    MODELS_DIR,
    SEED,
    AdamRegressor,  # noqa: F401  (resolves the adam_mb32 checkpoints when unpickled)
    ForwardOnceRegressor,
    relu,
    seed_suffix,
    uji_test,
)
from matplotlib.lines import Line2D
from predict import DATASETS, _split_and_scale

OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "plots", "layer_error_fo_basic"
)
RIDGE = 1e-3  # probe ridge strength, relative to n_train (features are standardised)
# Okabe-Ito palette, as in fig_spectrum.py
METHODS = (("adam_mb32", "Adam-Base-MB32", "#E69F00"), ("forward_once", "FF-Base", "#0072B2"))
FIG_W = 6.3
COLLECTIVE_W = 7.0  # one grid per method, every dataset as a panel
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


def bias_norm_rows(H):
    """Row-wise version of ``bias_norm``: append a bias neuron (1) and L2-normalise each row."""
    A = np.hstack([H, np.ones((len(H), 1))])
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)


def forward_layers_forward_once(model, X):
    """Forward-Once: every hidden layer gets the bias-normalised activity of the layer below, the
    output is the linear neuron on the last bias-normalised activity."""
    hidden, A = [], bias_norm_rows(X)
    for layer in range(model.nh):
        H = relu(A @ model.W[layer])
        hidden.append(H)
        A = bias_norm_rows(H)
    return hidden, A @ model.w_out + model.b_out


def forward_layers(model, X):
    """(post-ReLU activation of every hidden layer, network output) for a batch X."""
    if isinstance(model, ForwardOnceRegressor):
        return forward_layers_forward_once(model, X)
    hidden, H = [], X
    for layer in range(model.nl - 1):
        H = relu(H @ model.W[layer] + model.b[layer])
        hidden.append(H)
    return hidden, (H @ model.W[-1] + model.b[-1])[:, 0]


def check_forward(model, X, out) -> None:
    """The vectorised forward pass must reproduce the model's own per-sample prediction."""
    for i in range(5):
        assert np.isclose(model.predict(X[i]), out[i]), i


def probe_errors(F_tr, y_tr, F_te, y_te):
    """Train / test MSE of a ridge regression from features F to the target y."""
    mu, sd = F_tr.mean(axis=0), F_tr.std(axis=0)
    sd[sd < 1e-12] = 1.0  # dead units / constant inputs
    A_tr, A_te = (F_tr - mu) / sd, (F_te - mu) / sd
    ym = y_tr.mean()
    w = np.linalg.solve(
        A_tr.T @ A_tr + RIDGE * len(A_tr) * np.eye(A_tr.shape[1]), A_tr.T @ (y_tr - ym)
    )
    mse = lambda A, y: float(np.mean((A @ w + ym - y) ** 2))  # noqa: E731
    return mse(A_tr, y_tr), mse(A_te, y_te)


def checkpoint_seeds(dname, oname, mode):
    """Seeds with a checkpoint ``trained_models/<tag>_<mode>[_s<seed>].pkl``; the legacy name is SEED."""
    pat = re.compile(rf"{re.escape(dname)}_{re.escape(oname.replace(' ', '_'))}_{re.escape(mode)}(?:_s(\d+))?\.pkl")
    if not os.path.isdir(MODELS_DIR):
        return []
    seeds = set()
    for name in os.listdir(MODELS_DIR):
        m = pat.fullmatch(name)
        if m:
            seeds.add(int(m.group(1)) if m.group(1) else SEED)
    return sorted(seeds)


def load_checkpoint(dname, oname, mode, seed):
    path = os.path.join(
        MODELS_DIR, f"{dname}_{oname.replace(' ', '_')}_{mode}{seed_suffix(seed)}.pkl"
    )
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def layer_profile(model, X_tr, y_tr, X_te, y_te):
    """[(train, test)] MSE at input, hidden layer 1..L and output."""
    h_tr, out_tr = forward_layers(model, X_tr)
    h_te, out_te = forward_layers(model, X_te)
    check_forward(model, X_tr, out_tr)
    layers = [(X_tr, X_te)] + list(zip(h_tr, h_te, strict=False))
    prof = [probe_errors(a, y_tr, b, y_te) for a, b in layers]
    prof.append((float(np.mean((out_tr - y_tr) ** 2)), float(np.mean((out_te - y_te) ** 2))))
    return prof


def short_label(lab):
    return lab.replace("layer ", "L").replace("input", "in").replace("output", "out")


def plot_collective(rows) -> None:
    """Per seed: one grid per method with a small panel per dataset (train solid, test dashed)."""
    for seed in dict.fromkeys(r["seed"] for r in rows):
        plot_collective_seed([r for r in rows if r["seed"] == seed], seed)


def plot_collective_seed(rows, seed) -> None:
    """One grid per method with a small panel per dataset (train solid, test dashed)."""
    for mode, name, color in METHODS:
        mrows = [r for r in rows if r["method"] == mode]
        if not mrows:
            continue
        tags = list(dict.fromkeys(r["dataset"] for r in mrows))
        nrow = -(-len(tags) // COLLECTIVE_COLS)
        fig, axes = plt.subplots(
            nrow, COLLECTIVE_COLS, figsize=(COLLECTIVE_W, 1.9 * nrow + 0.5), squeeze=False
        )
        for ax, tag in zip(axes.flat, tags, strict=False):
            drows = [r for r in mrows if r["dataset"] == tag]
            x = np.arange(len(drows))
            ax.plot(
                x,
                [r["train_mse"] for r in drows],
                color=color,
                ls="-",
                marker="o",
                ms=2.5,
                label="train",
            )
            ax.plot(
                x,
                [r["test_mse"] for r in drows],
                color=color,
                ls="--",
                marker="s",
                ms=2.5,
                label="test",
            )
            ax.set_yscale("log")
            ax.set_xticks(x, [short_label(r["layer"]) for r in drows])
            ax.set_title(tag.replace("_", " "), fontsize=fs(7), pad=2)
            ax.tick_params(labelsize=fs(6))
        for ax in axes.flat[len(tags) :]:
            ax.set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("MSE (std. target)", fontsize=fs(7))
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0)
        )
        fig.suptitle(
            f"{name}: error over layers, all datasets (linear probe; last point = network output)",
            fontsize=fs(9),
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        path = os.path.join(OUT_DIR, f"collective_{mode}{seed_suffix(seed)}.pdf")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("saved", os.path.normpath(path))


def plot_overlay(rows) -> None:
    """Per seed: one axis per method with every dataset as a coloured line (see plot_overlay_seed)."""
    for seed in dict.fromkeys(r["seed"] for r in rows):
        plot_overlay_seed([r for r in rows if r["seed"] == seed], seed)


def plot_overlay_seed(rows, seed) -> None:
    """One axis per method with every dataset as a coloured line (train solid, test dashed).

    Each curve is divided by its own value at the input, so all curves start at 1 and only the
    slope / shape is compared: y = MSE(layer) / MSE(input) on a log axis (below 1 = the layer made
    the target more linearly decodable than the raw features).
    """
    curves = {}  # (mode, tag) -> (layer labels, train ratio, test ratio)
    for mode, _, _ in METHODS:
        mrows = [r for r in rows if r["method"] == mode]
        for tag in dict.fromkeys(r["dataset"] for r in mrows):
            drows = [r for r in mrows if r["dataset"] == tag]
            tr = np.array([r["train_mse"] for r in drows])
            te = np.array([r["test_mse"] for r in drows])
            curves[mode, tag] = ([r["layer"] for r in drows], tr / tr[0], te / te[0])
    if not curves:
        return
    for mode, name, _ in METHODS:
        tags = [t for m, t in curves if m == mode]
        if not tags:
            continue
        assert len(tags) <= len(OVERLAY_COLORS), "not enough overlay colours"
        mvals = np.concatenate([np.concatenate([curves[mode, t][1], curves[mode, t][2]]) for t in tags])
        ylim = (mvals.min() / 1.3, mvals.max() * 1.3)
        fig, ax = plt.subplots(figsize=(COLLECTIVE_W, 3.6))
        for color, marker, tag in zip(OVERLAY_COLORS, OVERLAY_MARKERS, tags, strict=False):
            labs, tr, te = curves[mode, tag]
            x = np.arange(len(labs))
            ax.plot(x, tr, color=color, ls="-", marker=marker, ms=3, label=tag.replace("_", " "))
            ax.plot(x, te, color=color, ls="--", marker=marker, ms=3)
        ax.axhline(1.0, color="0.5", lw=0.6, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_xticks(x, [short_label(layer) for layer in labs])
        ax.set_ylabel("MSE relative to input (input = 1)")
        ax.set_title(
            f"{name}: relative error over layers, all datasets (each curve starts at its input error)",
            loc="left",
            fontsize=fs(8),
            pad=2,
        )
        handles, labels = ax.get_legend_handles_labels()
        handles += [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--")]
        labels += ["train", "test"]
        ax.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
            fontsize=fs(6.5),
        )
        fig.tight_layout()
        path = os.path.join(OUT_DIR, f"overlay_{mode}{seed_suffix(seed)}.pdf")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("saved", os.path.normpath(path))


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output for every seed that has a checkpoint; one summary row per (seed, method, layer)."""
    tag = f"{dname}_{oname}"
    seeds = {m: checkpoint_seeds(dname, oname, m) for m, _, _ in METHODS}
    all_seeds = sorted(set().union(*seeds.values()))
    if not all_seeds:
        print(f"[skip] {tag}: no checkpoints in {MODELS_DIR}/")
        return []
    print(f"[seeds] {tag}: " + "  ".join(f"{m}={s}" for m, s in seeds.items()))
    rows = []
    for seed in all_seeds:
        rows += run_seed(dname, oname, X_all, y_all, seed)
    return rows


def run_seed(dname, oname, X_all, y_all, seed) -> list:
    """Plot one dataset/output of one seed, one separate figure per method; return one summary row per (method, layer)."""
    tag = f"{dname}_{oname}"
    models = {m: load_checkpoint(dname, oname, m, seed) for m, _, _ in METHODS}
    X_tr, y_tr, X_te, y_te = _split_and_scale(X_all, y_all, seed, test=uji_test(dname, oname))[:4]
    print(f"\ndataset={tag}  seed={seed}  n_train={len(X_tr)}  n_test={len(X_te)}  in_size={X_tr.shape[1]}")

    rows = []
    os.makedirs(OUT_DIR, exist_ok=True)
    for mode, name, color in METHODS:
        if models[mode] is None:
            print(f"[warn] {tag} seed {seed}: no {mode} checkpoint")
            continue
        prof = layer_profile(models[mode], X_tr, y_tr, X_te, y_te)
        n_hidden = len(prof) - 2
        labels = ["input"] + [f"layer {layer}" for layer in range(1, n_hidden + 1)] + ["output"]
        x = np.arange(len(prof))
        fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
        ax.plot(x, [p[0] for p in prof], color=color, ls="-", marker="o", ms=3, label="train")
        ax.plot(x, [p[1] for p in prof], color=color, ls="--", marker="s", ms=3, label="test")
        for lab, (tr, te) in zip(labels, prof, strict=False):
            rows.append(
                {
                    "seed": seed,
                    "method": mode,
                    "dataset": tag,
                    "layer": lab,
                    "train_mse": round(tr, 5),
                    "test_mse": round(te, 5),
                }
            )
            print(f"[{mode:>12}] {lab:>8}: train MSE={tr:.4f}  test MSE={te:.4f}")
        ax.set_yscale("log")
        ax.set_xticks(x, labels)
        ax.set_ylabel("MSE (standardised target)")
        ax.set_title(
            f"{name}, {tag.replace('_', ' ')}: error over layers (linear probe; last point = network output)",
            loc="left",
            fontsize=fs(9),
            pad=2,
        )
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        path = os.path.join(OUT_DIR, f"{tag}_{mode}{seed_suffix(seed)}.pdf")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("saved", os.path.normpath(path))
    return rows


def main(wanted) -> None:
    setup_style()
    scale_fonts()
    rows = []
    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        X, Y = loader()
        for oi, oname in enumerate(onames):
            rows += run(dname, oname, X, Y[:, oi] if Y.ndim == 2 else Y)
    if not rows:
        raise SystemExit("nothing plotted: no matching dataset with checkpoints")
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))
    plot_collective(rows)
    plot_overlay(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--datasets", type=str, default=None, help="comma-separated dataset names (default: all)"
    )
    args = ap.parse_args()
    main({d.strip() for d in args.datasets.split(",")} if args.datasets else None)
