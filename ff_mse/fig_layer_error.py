"""Error over layers of the FF-MSE baseline (train / test).

Loads the checkpoint ``trained_models/<tag>_forward_forward.pkl`` and the seeded split of ``data.py``
(no network training).  The layers of FF-MSE have no readout of their own, so the error at layer ``k``
is measured the same way as for the other probe methods of the thesis (Adam-Base, FF-Base):
a closed-form Ridge probe (lambda = 1, bias column, as in ``ff_res_distance_aware_neg_sampling``) fitted
on the L2-normalised activity of layer ``k`` on the training part of the split, and evaluated on it and
on the test part.  Rows, in the probe format read by ``../fig_layer1_share.py``:

  input      Ridge probe on the normalised raw input x / ||x||
  layer k    Ridge probe on the L2-normalised activity h_k of layer k
  output     the network's own prediction (the linear head on the group goodness of all layers)

The probes are fitted here, so this script does no gradient training, but it does refit the probes on the
training part of the split (closed form, deterministic).

Usage (from this folder):  python3 fig_layer_error.py [--datasets Diabetes,Airfoil]
Output: ../plots/layer_error_ff_mse/<tag>.pdf and summary.csv.  Datasets without a checkpoint are skipped.
"""

import argparse
import csv
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)              # data.py and model.py (needed for unpickling)
from data import DATASETS, SEED, iter_outputs, split_and_scale, uji_test  # noqa: E402
import model as _model  # noqa: E402,F401  - required so pickle can resolve the model class

MODELS_DIR = os.path.join(PROJECT, "trained_models")
MODE = "forward_forward"
METHOD = "ff_mse"
RIDGE_LAMBDA = 1.0       # same closed-form readout regularisation as the other FF methods of the thesis
OUT_DIR = os.path.join(os.path.dirname(PROJECT), "plots", f"layer_error_{METHOD}")
# Okabe-Ito palette, as in the other thesis figures
BLUE, ORANGE = "#0072B2", "#E69F00"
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


def l2_rows(m: np.ndarray) -> np.ndarray:
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)


def ridge_fit(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    """w = (R_b^T R_b + lambda I)^-1 R_b^T y with R_b = [R | 1] (as ``2_train_ff_regression._ridge_fit``)."""
    R_b = np.concatenate([R, np.ones((len(R), 1))], axis=1)
    return np.linalg.solve(R_b.T @ R_b + RIDGE_LAMBDA * np.eye(R_b.shape[1]), R_b.T @ y)


def ridge_predict(R: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.concatenate([R, np.ones((len(R), 1))], axis=1) @ w


def representations(net, X):
    """[input, layer 1, ..., layer L]: the representation of each stage the probes read."""
    a = net.normalize_input(X)
    reps = [a]
    for level in range(len(net.layers)):
        h = net.activity(level, a)
        reps.append(l2_rows(h))
        a = net.normalize(level, h)
    return reps


def load_checkpoint(tag: str):
    path = os.path.join(MODELS_DIR, f"{tag}_{MODE}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)["model"]


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output; return one summary row per layer (probe format)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    net = load_checkpoint(tag)
    if net is None:
        print(f"[skip] {tag}: no checkpoint {MODELS_DIR}/{tag}_{MODE}.pkl")
        return []
    X_tr, y_tr, X_te, y_te = split_and_scale(X_all, y_all, SEED, test=uji_test(dname, oname))[:4]
    print(f"\ndataset={tag}  n_train={len(X_tr)}  n_test={len(X_te)}  hidden={net.hidden}  norm={net.norm}")

    labels = ["input"] + [f"layer {l + 1}" for l in range(len(net.layers))] + ["output"]
    rep_tr, rep_te = representations(net, X_tr), representations(net, X_te)
    tr, te = [], []
    for R_tr, R_te in zip(rep_tr, rep_te):
        w = ridge_fit(R_tr, y_tr)
        tr.append(float(np.mean((ridge_predict(R_tr, w) - y_tr) ** 2)))
        te.append(float(np.mean((ridge_predict(R_te, w) - y_te) ** 2)))
    tr.append(float(np.mean((net.predict(X_tr) - y_tr) ** 2)))
    te.append(float(np.mean((net.predict(X_te) - y_te) ** 2)))

    rows = []
    for lab, a, b in zip(labels, tr, te):
        rows.append(dict(method=METHOD, dataset=tag, layer=lab, train_mse=round(a, 5), test_mse=round(b, 5)))
        print(f"{lab:>8}: train MSE={a:.4f}  test MSE={b:.4f}")

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    x = np.arange(len(labels))
    ax.plot(x, tr, color=BLUE, ls="-", marker="o", ms=3, label="train")
    ax.plot(x, te, color=ORANGE, ls="--", marker="s", ms=3, label="test")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("MSE (standardised target; UJI: [0, 1])")
    ax.set_title(f"{tag.replace('_', ' ')}: error over layers (Ridge probes; last point = network output)",
                 loc="left", fontsize=9, pad=2)
    ax.legend(frameon=False)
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
    os.makedirs(OUT_DIR, exist_ok=True)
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
