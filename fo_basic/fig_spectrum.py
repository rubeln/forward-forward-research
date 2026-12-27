"""Covariance spectrum of each hidden layer of the fo_basic regressors (Adam-MB32 and Forward-Once): trained vs. untrained.

Loads the trained checkpoints ``trained_models/<dname>_<oname>_{adam_mb32,forward_once}[_s<seed>].pkl`` and forwards
the standardised training split of each seed (the seeded 80/20 split of that seed, as in training). Every seed
that has a checkpoint of a method is processed: seed 42 (SEED) keeps the legacy file names, every other seed
writes its figure with an extra ``_s<seed>`` suffix before the extension, and its rows go into summary.csv
(column ``seed``, first column). The data come from the loaders of forward_once_regression_multiple.py, the
same ones the checkpoints were trained on.

Per hidden layer the representation handed to the next layer is centred and the eigenvalues of its
covariance are normalised to sum to one. Adam has no normalisation and uses plain bias vectors, so
that representation is the post-ReLU activation. Forward-Once hands over its bias-normalised activity.
The same network at the seeded initialisation of that seed (untrained) is drawn dotted as a reference.

Usage (from this folder):  ../.venv/bin/python fig_spectrum.py [--datasets Diabetes,Airfoil]
Output: ../plots/spectrum_fo_basic/<dname>_<oname>_{adam_mb32,forward_once}[_s<seed>].pdf and summary.csv (one row
        per seed / method / state / layer)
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

# The checkpoints were pickled from a script run as __main__, so pickle resolves
# AdamRegressor from this module's globals (predict.py relies on the same mechanism).
from forward_once_regression_multiple import (
    SEED,
    AdamRegressor,
    ForwardOnceRegressor,
    relu,
    seed_suffix,
    uji_test,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from predict import (  # DATASETS: (dataset name, loader, output labels), all of them
    DATASETS,
    _split_and_scale,
)

MODELS_DIR = "trained_models"
OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "plots", "spectrum_fo_basic"
)
EIG_FLOOR = 1e-10  # normalised eigenvalues below this are numerical zeros (dead units)
YLABEL_A = "Variance share per direction\n$\\lambda_i / \\sum_j \\lambda_j$ (unitless)"
YLABEL_B = "Cumulative variance share (unitless)"

# Okabe-Ito palette, as in the other thesis figures
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
FIG_W = 6.3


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


def spectrum(R):
    """Covariance eigenvalues of the rows of R, descending and normalised to sum to one."""
    lam = np.clip(np.linalg.eigvalsh(np.cov(R, rowvar=False, bias=True))[::-1], 0.0, None)
    return lam / lam.sum()


def effective_rank(lam):
    live = lam[lam > EIG_FLOOR]
    return float(np.exp(-(live * np.log(live)).sum()))


def checkpoint_seeds(dname, oname, method):
    """Seeds with a checkpoint ``trained_models/<tag>_<method>[_s<seed>].pkl``; the legacy name is SEED."""
    pat = re.compile(rf"{re.escape(dname)}_{re.escape(oname)}_{re.escape(method)}(?:_s(\d+))?\.pkl")
    if not os.path.isdir(MODELS_DIR):
        return []
    seeds = set()
    for name in os.listdir(MODELS_DIR):
        m = pat.fullmatch(name)
        if m:
            seeds.add(int(m.group(1)) if m.group(1) else SEED)
    return sorted(seeds)


def load_checkpoint(dname, oname, method, seed):
    with open(os.path.join(MODELS_DIR, f"{dname}_{oname}_{method}{seed_suffix(seed)}.pkl"), "rb") as f:
        return pickle.load(f)


def representations_adam(model, X):
    """Post-ReLU activations of every hidden layer of the Adam regressor.

    Adam has no L2 normalisation and no bias neuron, so the activation itself is what the next
    layer receives: raw and handed-over representations coincide.
    """
    H, raw = X, []
    for W, b in zip(model.W[:-1], model.b[:-1], strict=False):  # last layer is the linear output
        H = relu(H @ W + b)
        raw.append(H)
    return raw, raw


def check_representations_adam(model, X, raw) -> None:
    for i in range(5):
        acts = model._forward(X[i])[1]  # acts[0] is the input
        for layer, H in enumerate(raw):
            assert np.allclose(acts[layer + 1], H[i]), (layer, i)


def bias_norm_rows(H):
    """Row-wise ``bias_norm`` of forward_once_regression_multiple: append a bias neuron (1), L2-normalise."""
    A = np.hstack([H, np.ones((len(H), 1))])
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)


def representations_forward_once(model, X):
    """Forward-Once: ``raw`` is the post-ReLU activation, ``handed`` what the next layer receives
    (the bias-normalised activation, one dimension more than the layer's units)."""
    raw, handed = [], []
    A = bias_norm_rows(X)
    for layer in range(model.nh):
        H = relu(A @ model.W[layer])
        raw.append(H)
        handed.append(bias_norm_rows(H))
        A = handed[-1]
    return raw, handed


def check_representations_forward_once(model, X, raw) -> None:
    for i in range(5):
        acts = model._forward(X[i])[1]  # acts[l] is the post-ReLU activation of layer l
        for layer, H in enumerate(raw):
            assert np.allclose(acts[layer], H[i]), (layer, i)


# method -> (checkpoint class, representation fn, check fn, figure label, output file suffix)
METHODS = {
    "adam_mb32": (
        AdamRegressor,
        representations_adam,
        check_representations_adam,
        "Adam-Base-MB32",
        "_adam_mb32",
    ),
    "forward_once": (
        ForwardOnceRegressor,
        representations_forward_once,
        check_representations_forward_once,
        "FF-Base",
        "_forward_once",
    ),
}


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output for every seed and method with a checkpoint; one summary row per (seed, method, state, layer)."""
    tag = f"{dname}_{oname}"
    seeds = {m: checkpoint_seeds(dname, oname, m) for m in METHODS}
    all_seeds = sorted(set().union(*seeds.values()))
    if not all_seeds:
        print(f"[skip] {tag}: no checkpoints in {MODELS_DIR}/")
        return []
    print(f"[seeds] {tag}: " + "  ".join(f"{m}={s}" for m, s in seeds.items()))
    rows = []
    for seed in all_seeds:
        X_tr = _split_and_scale(X_all, y_all, seed, test=uji_test(dname, oname))[0]
        for method in METHODS:
            if seed not in seeds[method]:
                print(f"[warn] {tag} seed {seed}: no {method} checkpoint")
                continue
            rows += run_method(method, dname, oname, X_tr, seed)
    return rows


def run_method(method, dname, oname, X_tr, seed) -> list:
    """Plot one method on one dataset/output of one seed; return one summary row per (state, layer)."""
    cls, rep_fn, check_fn, label, suffix = METHODS[method]
    tag = f"{dname}_{oname}"
    trained = load_checkpoint(dname, oname, method, seed)
    init = cls(X_tr.shape[1], seed)

    spectra, raw_ranks = {}, {}
    for name, model in (("trained", trained), ("init", init)):
        raw, handed = rep_fn(model, X_tr)
        check_fn(model, X_tr, raw)
        spectra[name] = [spectrum(R) for R in handed]
        raw_ranks[name] = [effective_rank(spectrum(H)) for H in raw]

    print(
        f"\nmethod={method}  dataset={tag}  seed={seed}  n_train={len(X_tr)}  in_size={X_tr.shape[1]}  "
        f"hidden={[len(lam) for lam in spectra['trained']]}"
    )
    rows = []
    for name in ("trained", "init"):
        for level, lam in enumerate(spectra[name]):
            k90, k99 = (int(np.searchsorted(np.cumsum(lam), q)) + 1 for q in (0.90, 0.99))
            rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "dataset": tag,
                    "state": name,
                    "layer": level + 1,
                    "units": len(lam),
                    "effective_rank": round(effective_rank(lam), 3),
                    "dims_90": k90,
                    "dims_99": k99,
                    "top1_share": round(float(lam[0]), 4),
                    "null_directions": int(np.sum(lam <= EIG_FLOOR)),
                }
            )
            print(
                f"[{name:>7}] layer {level + 1} ({len(lam)} units): "
                f"effective rank={effective_rank(lam):.2f}  dims for 90%={k90}  99%={k99}  "
                f"largest eigenvalue share={lam[0]:.3f}  null directions={rows[-1]['null_directions']}  "
                f"[raw activations: effective rank={raw_ranks[name][level]:.2f}]"
            )

    colors = [BLUE, ORANGE, GREEN]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    for name, style in (
        ("init", {"ls": ":", "lw": 1.0, "alpha": 0.8}),
        ("trained", {"ls": "-", "marker": "o", "ms": 3}),
    ):
        for level, lam in enumerate(spectra[name]):
            lam = lam[lam > EIG_FLOOR]
            i = np.arange(1, len(lam) + 1)
            ax1.plot(i, lam, color=colors[level], **style)
            ax2.plot(i, np.cumsum(lam), color=colors[level], **style)
    ax1.set_yscale("log")
    ax1.set_xlabel("eigenvalue index $i$")
    ax1.set_ylabel(YLABEL_A)
    ax1.set_title(f"(a) {label}: normalised covariance spectrum", loc="left", fontsize=9, pad=2)
    ax2.set_xlabel("eigenvalue index $i$")
    ax2.set_ylabel(YLABEL_B)
    ax2.set_ylim(0, 1.02)
    ax2.set_title(f"(b) {label}: cumulative explained variance", loc="left", fontsize=9, pad=2)
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [
        Line2D([], [], color=c, marker="o", ms=3, label=f"layer {layer + 1} ({len(lam)} units)")
        for layer, (c, lam) in enumerate(zip(colors, spectra["trained"], strict=False))
    ]
    handles.append(Line2D([], [], color="0.4", ls=":", lw=1.0, label="untrained (same init)"))
    ax1.legend(handles=handles, loc="upper right", frameon=False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}{suffix}{seed_suffix(seed)}.pdf")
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
        for oi, oname in enumerate(onames):
            rows += run(dname, oname, X, Y[:, oi] if Y.ndim == 2 else Y)
    if not rows:
        raise SystemExit("no dataset matched --datasets")
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--datasets", type=str, default=None, help="comma-separated dataset names (default: all)"
    )
    args = ap.parse_args()
    main({d.strip() for d in args.datasets.split(",")} if args.datasets else None)
