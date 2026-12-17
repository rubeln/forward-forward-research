"""Covariance spectrum of each hidden layer of the Forward-Once and Adam regressors: trained vs. untrained.

Loads the trained checkpoints ``trained_models/<dname>_<oname>_{forward_once,adam}.pkl`` and
forwards the standardised training split (same 80/20 split and seed as training). The data come
from the loaders of forward_once_regression_multiple.py, the same ones the checkpoints were trained on.

Per hidden layer the representation handed to the next layer is centred and the eigenvalues of its
covariance are normalised to sum to one. For Forward-Once that representation is L2-normalised
with a bias neuron; for Adam (no normalisation, plain bias vectors) it is the post-ReLU activation.
The same network at its seeded initialisation (untrained) is drawn dotted as a reference.

Prints (not part of the figure): effective rank, number of directions carrying 90 % / 99 % of the
variance, the largest eigenvalue share and the number of null directions. Same layout and output
format as ../ff_distance_aware_neg_sampling/fig_spectrum.py, so the two summaries can be compared
directly.

Usage (from this folder):  ../.venv/bin/python fig_spectrum.py [--datasets Diabetes,Airfoil]
Output: ../plots/spectrum_fo_basic/<dname>_<oname>.pdf (Forward-Once), <dname>_<oname>_adam.pdf
        (Adam) and summary.csv (one row per method/state/layer)
"""

import argparse
import csv
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# The checkpoints were pickled from a script run as __main__, so pickle resolves
# ForwardOnceRegressor from this module's globals (predict.py relies on the same mechanism).
from forward_once_regression_multiple import (
    SEED, AdamRegressor, ForwardOnceRegressor, load_airfoil, load_auto_mpg, load_bike_sharing,
    load_california_housing, load_concrete, load_diabetes, load_energy_efficiency,
    load_superconductivity, load_wine_quality, relu, uji_test)
from predict import _split_and_scale

MODELS_DIR = "trained_models"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots", "spectrum_fo_basic")
EIG_FLOOR = 1e-10        # normalised eigenvalues below this are numerical zeros (dead units)
YLABEL_A = "Variance share per direction\n$\\lambda_i / \\sum_j \\lambda_j$ (unitless)"
YLABEL_B = "Cumulative variance share (unitless)"

# (dataset name, loader, output labels), as in predict.py
DATASETS = [
    ("California_Housing", load_california_housing, ["MedHouseVal"]),
    ("Diabetes", load_diabetes, ["Progress"]),
    ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
    ("Concrete", load_concrete, ["Compressive_Strength"]),
    ("Airfoil", load_airfoil, ["Sound_Pressure"]),
    ("Wine_Quality", load_wine_quality, ["Quality"]),
    ("Bike_Sharing", load_bike_sharing, ["Count"]),
    ("Auto_MPG", load_auto_mpg, ["MPG"]),
]

# Okabe-Ito palette, as in the other thesis figures
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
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


def representations(model, X):
    """Raw activations h of every hidden layer and what each layer hands to the next one."""
    ones = np.ones((len(X), 1))
    A = np.append(X, ones, axis=1)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    raw, handed = [], []
    for W in model.W:
        H = relu(A @ W)
        B = np.append(H, ones, axis=1)
        norm = np.linalg.norm(B, axis=1, keepdims=True) + 1e-8
        raw.append(H)
        handed.append(H / norm)
        A = B / norm
    return raw, handed


def check_representations(model, X, raw) -> None:
    """The vectorised forward pass must reproduce the model's own per-sample forward pass."""
    for i in range(5):
        acts = model._forward(X[i])[1]
        for layer, H in enumerate(raw):
            assert np.allclose(acts[layer], H[i]), (layer, i)


def spectrum(R):
    """Covariance eigenvalues of the rows of R, descending and normalised to sum to one."""
    lam = np.clip(np.linalg.eigvalsh(np.cov(R, rowvar=False, bias=True))[::-1], 0.0, None)
    return lam / lam.sum()


def effective_rank(lam):
    live = lam[lam > EIG_FLOOR]
    return float(np.exp(-(live * np.log(live)).sum()))


def load_checkpoint(dname, oname, method):
    with open(os.path.join(MODELS_DIR, f"{dname}_{oname}_{method}.pkl"), "rb") as f:
        return pickle.load(f)


def representations_adam(model, X):
    """Post-ReLU activations of every hidden layer of the Adam regressor.

    Adam has no L2 normalisation and no bias neuron, so the activation itself is what the next
    layer receives: raw and handed-over representations coincide.
    """
    H, raw = X, []
    for W, b in zip(model.W[:-1], model.b[:-1]):     # last layer is the linear output
        H = relu(H @ W + b)
        raw.append(H)
    return raw, raw


def check_representations_adam(model, X, raw) -> None:
    for i in range(5):
        acts = model._forward(X[i])[1]               # acts[0] is the input
        for layer, H in enumerate(raw):
            assert np.allclose(acts[layer + 1], H[i]), (layer, i)


# method -> (checkpoint class, representation fn, check fn, figure label, output file suffix)
METHODS = {
    "forward_once": (ForwardOnceRegressor, representations, check_representations, "Forward-Once", ""),
    "adam": (AdamRegressor, representations_adam, check_representations_adam, "Adam", "_adam"),
}


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output for every method; return one summary row per (method, state, layer)."""
    X_tr = _split_and_scale(X_all, y_all, SEED, test=uji_test(dname, oname))[0]
    rows = []
    for method in METHODS:
        rows += run_method(method, dname, oname, X_tr)
    return rows


def run_method(method, dname, oname, X_tr) -> list:
    """Plot one method on one dataset/output; return one summary row per (state, layer)."""
    cls, rep_fn, check_fn, label, suffix = METHODS[method]
    tag = f"{dname}_{oname}"
    trained = load_checkpoint(dname, oname, method)
    init = cls(X_tr.shape[1])

    spectra, raw_ranks = {}, {}
    for name, model in (("trained", trained), ("init", init)):
        raw, handed = rep_fn(model, X_tr)
        check_fn(model, X_tr, raw)
        spectra[name] = [spectrum(R) for R in handed]
        raw_ranks[name] = [effective_rank(spectrum(H)) for H in raw]

    print(f"\nmethod={method}  dataset={tag}  n_train={len(X_tr)}  in_size={X_tr.shape[1]}  "
          f"hidden={[len(lam) for lam in spectra['trained']]}")
    rows = []
    for name in ("trained", "init"):
        for level, lam in enumerate(spectra[name]):
            k90, k99 = (int(np.searchsorted(np.cumsum(lam), q)) + 1 for q in (0.90, 0.99))
            rows.append(dict(method=method, dataset=tag, state=name, layer=level + 1, units=len(lam),
                             effective_rank=round(effective_rank(lam), 3), dims_90=k90, dims_99=k99,
                             top1_share=round(float(lam[0]), 4),
                             null_directions=int(np.sum(lam <= EIG_FLOOR))))
            print(f"[{name:>7}] layer {level + 1} ({len(lam)} units): "
                  f"effective rank={effective_rank(lam):.2f}  dims for 90%={k90}  99%={k99}  "
                  f"largest eigenvalue share={lam[0]:.3f}  null directions={rows[-1]['null_directions']}  "
                  f"[raw activations: effective rank={raw_ranks[name][level]:.2f}]")

    colors = [BLUE, ORANGE, GREEN]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    for name, style in (("init", dict(ls=":", lw=1.0, alpha=0.8)),
                        ("trained", dict(ls="-", marker="o", ms=3))):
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
    handles = [Line2D([], [], color=c, marker="o", ms=3, label=f"layer {l + 1} ({len(lam)} units)")
               for l, (c, lam) in enumerate(zip(colors, spectra["trained"]))]
    handles.append(Line2D([], [], color="0.4", ls=":", lw=1.0, label="untrained (same init)"))
    ax1.legend(handles=handles, loc="upper right", frameon=False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}{suffix}.pdf")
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
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated dataset names (default: all)")
    args = ap.parse_args()
    main({d.strip() for d in args.datasets.split(",")} if args.datasets else None)
