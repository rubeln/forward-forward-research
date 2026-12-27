"""Error over layers of the Residual Goodness Landscape FF regressor (train / validation / test).

Loads the checkpoints ``trained_models/<dname>_<oname>_forward_forward[_s<seed>].pkl`` (no training) and recomputes,
for each seed that has a checkpoint, the fit / validation / test split of that seed's training run: seeded 80/20 split,
validation carved from the training portion with seed + 1 (as generate_data.py). Seed 42 (SEED) keeps the legacy file names;
every other seed writes its figures with an extra ``_s<seed>`` suffix before the extension and adds its rows to
summary.csv (column ``seed``, first column). The model is a residual
cascade whose prediction is the sum of the per-layer predictions, so the error at layer l is the
MSE (standardised target) of the cascade truncated after layer l, via ``depth_profile``. Layer 0
is the training-mean predictor (the mean of the training portion's target, fit and validation together),
i.e. the MSE before any layer contributed.
The layer count the checkpoint uses at inference (chosen on the validation split) is marked.

Usage (from this folder):  ../../.venv/bin/python fig_layer_error.py [--datasets Diabetes,Airfoil]
Output: ../../plots/layer_error_ff_residual_goodness_landscape/<dname>_<oname>[_s<seed>].pdf,
collective_<mode>[_s<seed>].pdf, overlay_<mode>[_s<seed>].pdf and summary.csv (the project directory is put on sys.path and the checkpoints are read
from its trained_models/, so the working directory does not matter).
Datasets / outputs without a checkpoint in trained_models/ are skipped.

Notation follows the thesis symbol list: y-hat^(k) is the cascade truncated after layer k, k* the selected
number of active layers, D_fit / D_val the fit and validation set.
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
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# common.py puts the project directory on sys.path (generate_data, model) and shares the figure style,
# so it must be imported before them
from common import BLUE, FIG_W, GREEN, ORANGE, PROJECT, setup_style  # isort: skip
import model as _model  # noqa: E402, F401  - required so pickle can resolve the model class
from generate_data import DATASETS, SEED, iter_outputs, seed_suffix, split_and_scale, uji_test  # noqa: E402

MODELS_DIR = os.path.join(PROJECT, "trained_models")
MODE = "forward_forward"
VAL_FRACTION = 0.125  # of the training portion, as in generate_data.py
OUT_DIR = os.path.join(
    os.path.dirname(PROJECT), "plots", f"layer_error_{os.path.basename(PROJECT)}"
)
# (split, colour, linestyle, marker, legend label); the last is the thesis name of the set
SPLITS = (
    ("fit", BLUE, "-", "o", r"fit $\mathcal{D}_{\mathrm{fit}}$"),
    ("val", GREEN, ":", "^", r"validation $\mathcal{D}_{\mathrm{val}}$"),
    ("test", ORANGE, "--", "s", "test"),
)
TITLE = "FF-RGL"
XLABEL = r"layers $k$ in the cascade ($k=0$: training mean)"
YLABEL = r"MSE of $\hat{y}^{(k)}$ (standardized target)"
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


def checkpoint_seeds(tag: str) -> list:
    """Seeds with a checkpoint ``trained_models/<tag>_forward_forward[_s<seed>].pkl``; the legacy name is SEED."""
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
        return pickle.load(f)


def fit_val_test(X, y, seed: int, test=None) -> dict:
    """The fit / validation / test split of the training run of ``seed`` (standardised data)."""
    X_tr, y_tr, X_te, y_te = split_and_scale(X, y, seed, test=test)[:4]
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(X_tr))
    n_val = max(1, int(len(X_tr) * VAL_FRACTION))
    return {
        "fit": (X_tr[order[n_val:]], y_tr[order[n_val:]]),
        "val": (X_tr[order[:n_val]], y_tr[order[:n_val]]),
        "test": (X_te, y_te),
    }


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output for every seed with a checkpoint; one summary row per (seed, split, layer)."""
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
    """Plot one dataset/output of one seed; return one summary row per (split, layer)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    bundle = load_checkpoint(tag, seed)
    if bundle is None:
        print(f"[skip] {tag} seed {seed}: no checkpoint {MODELS_DIR}/{tag}_{MODE}{seed_suffix(seed)}.pkl")
        return []
    net, active = bundle["model"], int(bundle["active_depth"])
    splits = fit_val_test(X_all, y_all, seed, test=uji_test(dname, oname))
    n_layers = len(net.layers)
    print(
        f"\ndataset={tag}  seed={seed}  "
        + "  ".join(f"n_{k}={len(v[0])}" for k, v in splits.items())
        + f"  layers={n_layers}  active depth={active}"
    )

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    x = np.arange(n_layers + 1)
    rows = []
    # UJI's target is min-max scaled, so zero is the training minimum, not the training mean
    mu = float(np.mean(np.concatenate([splits["fit"][1], splits["val"][1]])))
    for name, color, ls, marker, label in SPLITS:
        X, y = splits[name]
        mse = np.concatenate(([float(np.mean((y - mu) ** 2))], net.depth_profile(X, y)))
        ax.plot(x, mse, color=color, ls=ls, marker=marker, ms=3, label=label)
        for layer, v in enumerate(mse):
            rows.append(
                {
                    "seed": seed,
                    "method": MODE,
                    "dataset": tag,
                    "split": name,
                    "layer": layer,
                    "mse": round(float(v), 5),
                }
            )
        print(f"[{name:>4}] MSE per layer 0..{n_layers}: " + "  ".join(f"{v:.4f}" for v in mse))
    ax.axvline(active, color="0.4", ls="-.", lw=0.8, label=r"selected depth $k^{\ast}$")
    ax.set_yscale("log")
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"{tag.replace('_', ' ')}: error over layers", loc="left", fontsize=9, pad=2)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


def plot_overview(rows) -> None:
    """Per seed: see plot_overview_seed."""
    for seed in dict.fromkeys(r["seed"] for r in rows):
        plot_overview_seed([r for r in rows if r["seed"] == seed], seed)


def plot_overview_seed(rows, seed) -> None:
    """Two overviews over all datasets. Collective: one panel per dataset with its absolute MSE per layer.
    Overlay: every dataset on one axis, relative to its own layer-0 error (the training mean), so each
    curve starts at 1 and only the slope / shape is compared (fit solid, test dashed)."""
    tags = list(dict.fromkeys(r["dataset"] for r in rows))
    series = {
        (tag, name): np.array(
            [r["mse"] for r in rows if r["dataset"] == tag and r["split"] == name]
        )
        for tag in tags
        for name, *_ in SPLITS
    }
    x = np.arange(len(series[tags[0], "fit"]))
    os.makedirs(OUT_DIR, exist_ok=True)

    nrow = -(-len(tags) // COLLECTIVE_COLS)
    fig, axes = plt.subplots(
        nrow, COLLECTIVE_COLS, figsize=(COLLECTIVE_W, 1.9 * nrow + 0.5), squeeze=False
    )
    for ax, tag in zip(axes.flat, tags, strict=False):
        for name, color, ls, marker, label in SPLITS:
            ax.plot(x, series[tag, name], color=color, ls=ls, marker=marker, ms=2.5, label=label)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(tag.replace("_", " "), fontsize=7, pad=2)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(tags) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"MSE of $\hat{y}^{(k)}$ (standardized)", fontsize=7)
    for idx, ax in enumerate(axes.flat[: len(tags)]):
        if idx + COLLECTIVE_COLS >= len(tags):  # lowest visible panel of its column
            ax.set_xlabel(r"layers $k$", fontsize=7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0)
    )
    fig.suptitle(
        f"{TITLE}: error over layers, all datasets ($k=0$: training mean)", fontsize=9, y=0.995
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(OUT_DIR, f"collective_{MODE}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))

    assert len(tags) <= len(OVERLAY_COLORS), "not enough overlay colours"
    rel = {k: v / v[0] for k, v in series.items()}
    fig, ax = plt.subplots(figsize=(COLLECTIVE_W, 3.6))
    for color, marker, tag in zip(OVERLAY_COLORS, OVERLAY_MARKERS, tags, strict=False):
        for name, ls in (("fit", "-"), ("test", "--")):
            ax.plot(
                x,
                rel[tag, name],
                color=color,
                ls=ls,
                marker=marker,
                ms=3,
                label=tag.replace("_", " ") if name == "fit" else None,
            )
    allv = np.concatenate(list(rel.values()))
    ax.axhline(1.0, color="0.5", lw=0.6, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(allv.min() / 1.3, allv.max() * 1.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(r"MSE of $\hat{y}^{(k)}$ relative to $k=0$")
    ax.set_title(
        f"{TITLE}: relative error over layers, all datasets", loc="left", fontsize=8, pad=2
    )
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--")]
    labels += ["fit", "test"]
    ax.legend(
        handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6.5
    )
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"overlay_{MODE}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))


def main(wanted) -> None:
    setup_style()
    rows = []
    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            rows += run(dname, oname, X, y)
    if not rows:
        raise SystemExit("nothing plotted: no matching dataset with checkpoints")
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
