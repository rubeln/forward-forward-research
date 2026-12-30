"""Covariance spectrum of each layer's representation after training: FO-RCT.

Loads the checkpoints ``trained_models/<tag>_forward_once[_s<seed>].pkl`` and the training part of the split of
``data.py`` of each seed (no training).  Every seed that has a checkpoint is processed: seed 42 (SEED) keeps the
legacy file names, every other seed writes its figure with an extra ``_s<seed>`` suffix before the extension
and adds its rows to summary.csv (column ``seed``, first column).  For every layer the representation of its own units, the L2-normalised
ReLU activity ``h / ||h||``, is centred and the eigenvalues of its covariance are normalised to sum to
one.  The same network at the seeded initialisation of that seed (untrained, with its normalisation statistics
recomputed on the training data as at the end of training) is drawn dotted as a reference, since the
spectrum of a layer is also shaped by its input.

Skip connections: layers 2.. receive ``[bias_norm(h_prev), bias_norm(x)]``, so the raw input reaches every
layer.  The spectrum is measured on each layer's own output h only, not on that concatenation: adding x
would put the rank of the input features into the measurement and hide whether the layer's units collapse.
Same quantity and output format as ``../fo_basic/fig_spectrum.py`` (forward_once), so the effect of the
skip connections and the residual cascade targets on dimensional collapse can be read off by comparing
the two summaries.

Prints (not part of the figure): effective rank, number of directions carrying 90 % / 99 % of
the variance, the largest eigenvalue share and the number of null directions.

Usage (from this folder):  python3 fig_spectrum.py [--datasets Diabetes,Airfoil]
Output: ../plots/spectrum_fo_rct/<tag>[_s<seed>].pdf and summary.csv (one row per seed / state / layer).
Datasets without a checkpoint are skipped.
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
from matplotlib.ticker import MaxNLocator

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)  # data.py and model.py (needed for unpickling)
from data import DATASETS, SEED, iter_outputs, seed_suffix, split_and_scale, uji_test  # noqa: E402
from model import FORCTRegressor  # noqa: E402

MODELS_DIR = os.path.join(PROJECT, "trained_models")
MODE = "forward_once"
METHOD = "fo_rct"  # method key of the summary.csv files read by fig_depth_collapse.py
EIG_FLOOR = 1e-10  # normalised eigenvalues below this are numerical zeros (dead units)
OUT_DIR = os.path.join(os.path.dirname(PROJECT), "plots", "spectrum_fo_rct")
YLABEL_A = "Variance share per direction\n$\\lambda_i / \\sum_j \\lambda_j$ (unitless)"
YLABEL_B = "Cumulative variance share (unitless)"

# Okabe-Ito palette, as in the other thesis figures
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
COLORS = [BLUE, ORANGE, GREEN]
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


def load_trained(tag: str, seed: int):
    path = os.path.join(MODELS_DIR, f"{tag}_{MODE}{seed_suffix(seed)}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)["model"]


def activities(net, X):
    """Raw ReLU activity h of every layer (the representation whose spectrum is measured), through the skip cascade.

    FO-RCT has no batch-normalisation state, so one forward sweep of the model gives the activities directly.
    """
    return net._cascade(X)[2]


def l2_rows(m: np.ndarray) -> np.ndarray:
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)


def spectrum(R):
    """Covariance eigenvalues of the rows of R, descending and normalised to sum to one."""
    lam = np.clip(np.linalg.eigvalsh(np.cov(R, rowvar=False, bias=True))[::-1], 0.0, None)
    return lam / lam.sum()


def effective_rank(lam):
    live = lam[lam > EIG_FLOOR]
    return float(np.exp(-(live * np.log(live)).sum()))


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output for every seed with a checkpoint; one summary row per (seed, state, layer)."""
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
    """Plot one dataset/output of one seed; return one summary row per (state, layer)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    trained = load_trained(tag, seed)
    if trained is None:
        print(f"[skip] {tag} seed {seed}: no checkpoint {MODELS_DIR}/{tag}_{MODE}{seed_suffix(seed)}.pkl")
        return []
    X_tr = split_and_scale(X_all, y_all, seed, test=uji_test(dname, oname))[0]
    init = FORCTRegressor(
        X_tr.shape[1], hidden=trained.hidden, seed=seed
    )  # untrained reference, same init

    spectra, raw_ranks = {}, {}
    for name, net in (("trained", trained), ("init", init)):
        raw = activities(net, X_tr)
        spectra[name] = [spectrum(l2_rows(H)) for H in raw]
        raw_ranks[name] = [effective_rank(spectrum(H)) for H in raw]

    print(
        f"\ndataset={tag}  seed={seed}  n_train={len(X_tr)}  in_size={X_tr.shape[1]}  hidden={trained.hidden}  "
        f"(input skip connections, residual cascade)"
    )
    rows = []
    for name in ("trained", "init"):
        for level, lam in enumerate(spectra[name]):
            k90, k99 = (int(np.searchsorted(np.cumsum(lam), q)) + 1 for q in (0.90, 0.99))
            rows.append(
                {
                    "seed": seed,
                    "method": METHOD,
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    for name, style in (
        ("init", {"ls": ":", "lw": 1.0, "alpha": 0.8}),
        ("trained", {"ls": "-", "marker": "o", "ms": 3}),
    ):
        for level, lam in enumerate(spectra[name]):
            lam = lam[lam > EIG_FLOOR]
            i = np.arange(1, len(lam) + 1)
            ax1.plot(i, lam, color=COLORS[level], **style)
            ax2.plot(i, np.cumsum(lam), color=COLORS[level], **style)
    ax1.set_yscale("log")
    ax1.set_xlabel("eigenvalue index $i$")
    ax1.set_ylabel(YLABEL_A)
    ax1.set_title("(a) FF-RCT normalised covariance spectrum", loc="left", fontsize=9, pad=2)
    ax2.set_xlabel("eigenvalue index $i$")
    ax2.set_ylabel(YLABEL_B)
    ax2.set_ylim(0, 1.02)
    ax2.set_title("(b) FF-RCT cumulative explained variance", loc="left", fontsize=9, pad=2)
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [
        Line2D([], [], color=c, marker="o", ms=3, label=f"layer {layer + 1} ({h} units)")
        for layer, (c, h) in enumerate(zip(COLORS, trained.hidden, strict=False))
    ]
    handles.append(Line2D([], [], color="0.4", ls=":", lw=1.0, label="untrained (same init)"))
    ax1.legend(handles=handles, loc="upper right", frameon=False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}{seed_suffix(seed)}.pdf")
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
        raise SystemExit("no trained model found")
    os.makedirs(OUT_DIR, exist_ok=True)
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
