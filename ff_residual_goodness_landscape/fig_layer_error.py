"""Error over layers of the Residual Goodness Landscape FF regressor (train / validation / test).

Loads the checkpoint ``trained_models/<dname>_<oname>_forward_forward.pkl`` (no training) and recomputes
the fit / validation / test split of the training run: seeded 80/20 split, validation carved from the training portion with seed SEED + 1 (as generate_data.py). The model is a residual
cascade whose prediction is the sum of the per-layer predictions, so the error at layer l is the
MSE (standardised target) of the cascade truncated after layer l, via ``depth_profile``. Layer 0
is the constant-zero prediction (the training mean), i.e. the MSE before any layer contributed.
The layer count the checkpoint uses at inference (chosen on the validation split) is marked.

Usage (from this folder):  ../.venv/bin/python fig_layer_error.py [--datasets Diabetes,Airfoil]
Output: ../plots/layer_error_ff_residual_goodness_landscape/<dname>_<oname>.pdf and summary.csv
Datasets / outputs without a checkpoint in trained_models/ are skipped.
"""

import argparse
import csv
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from generate_data import DATASETS, SEED, iter_outputs, split_and_scale
import model as _model  # noqa: F401  - required so pickle can resolve the model class

MODELS_DIR = "trained_models"
MODE = "forward_forward"
VAL_FRACTION = 0.125     # of the training portion, as in generate_data.py
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots", "layer_error_ff_residual_goodness_landscape")
# Okabe-Ito palette, as in the other thesis figures
BLUE, GREEN, ORANGE = "#0072B2", "#009E73", "#E69F00"
SPLITS = (("fit", BLUE, "-", "o"), ("val", GREEN, ":", "^"), ("test", ORANGE, "--", "s"))
FIG_W = 6.3


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42,
    })


def load_checkpoint(tag: str):
    path = os.path.join(MODELS_DIR, f"{tag}_{MODE}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def fit_val_test(X, y) -> dict:
    """The fit / validation / test split of the training run (standardised data)."""
    X_tr, y_tr, X_te, y_te = split_and_scale(X, y, SEED)[:4]
    rng = np.random.default_rng(SEED + 1)
    order = rng.permutation(len(X_tr))
    n_val = max(1, int(len(X_tr) * VAL_FRACTION))
    return {"fit": (X_tr[order[n_val:]], y_tr[order[n_val:]]),
            "val": (X_tr[order[:n_val]], y_tr[order[:n_val]]),
            "test": (X_te, y_te)}


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output; return one summary row per (split, layer)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    bundle = load_checkpoint(tag)
    if bundle is None:
        print(f"[skip] {tag}: no checkpoint {MODELS_DIR}/{tag}_{MODE}.pkl")
        return []
    net, active = bundle["model"], int(bundle["active_depth"])
    splits = fit_val_test(X_all, y_all)
    n_layers = len(net.layers)
    print(f"\ndataset={tag}  " + "  ".join(f"n_{k}={len(v[0])}" for k, v in splits.items())
          + f"  layers={n_layers}  active depth={active}")

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    x = np.arange(n_layers + 1)
    rows = []
    for name, color, ls, marker in SPLITS:
        X, y = splits[name]
        mse = np.concatenate(([float(np.mean(y ** 2))], net.depth_profile(X, y)))
        ax.plot(x, mse, color=color, ls=ls, marker=marker, ms=3, label=name)
        for layer, v in enumerate(mse):
            rows.append(dict(method=MODE, dataset=tag, split=name, layer=layer, mse=round(float(v), 5)))
        print(f"[{name:>4}] MSE per layer 0..{n_layers}: " + "  ".join(f"{v:.4f}" for v in mse))
    ax.axvline(active, color="0.4", ls="-.", lw=0.8, label="selected depth")
    ax.set_yscale("log")
    ax.set_xlabel("layers in the cascade (0 = training mean)")
    ax.set_ylabel("MSE (standardised target)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"{tag.replace('_', ' ')}: error over layers", loc="left", fontsize=9, pad=2)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated dataset names (default: all)")
    args = ap.parse_args()
    main({d.strip() for d in args.datasets.split(",")} if args.datasets else None)
