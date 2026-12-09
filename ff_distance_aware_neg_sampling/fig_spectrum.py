"""Covariance spectrum of each layer's representation after training: distance-aware FF.

Loads the trained model of ``models/<tag>_ff_distance_aware.npz`` and forwards the training
inputs with the label slot zero-padded, exactly as the readout does. For every layer the
representation handed to the next layer, L2-normalised relu(a @ W), is centred and the
eigenvalues of its covariance are normalised to sum to one. The same network at its seeded
initialisation (untrained) is drawn dotted as a reference, since the spectrum of a layer is also
shaped by its input (here only ``in_size + 1`` features reach layer 1).

Prints (not part of the figure): effective rank, number of directions carrying 90 % / 99 % of
the variance, the largest eigenvalue share and the number of null directions. Same layout and
output format as ../fo_basic/fig_spectrum.py, so the two summaries can be compared directly.

Usage (from this folder):  ../.venv/bin/python fig_spectrum.py [--tag Diabetes_Progress]
Without --tag every dataset in data/ is processed.
Output: ../plots/spectrum_ffda/<tag>.pdf and ../plots/spectrum_ffda/summary.csv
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
from matplotlib.ticker import MaxNLocator

train = importlib.import_module("2_train_ff_regression")

METHOD = "ff_distance_aware"
EIG_FLOOR = 1e-10        # normalised eigenvalues below this are numerical zeros (dead units)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots", "spectrum_ffda")
YLABEL_A = "Variance share per direction\n$\\lambda_i / \\sum_j \\lambda_j$ (unitless)"
YLABEL_B = "Cumulative variance share (unitless)"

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


def load_trained(tag: str, in_size: int) -> train.DistanceAwareFFRegressor:
    with np.load(os.path.join(train.MODELS_DIR, f"{tag}_ff_distance_aware.npz")) as m:
        model = train.DistanceAwareFFRegressor(int(m["in_size"]), hidden=[int(h) for h in m["hidden"]],
                                               theta=float(m["theta"]))
        model.W = [m[f"W_{l}"] for l in range(len(model.hidden))]
        model.w_readout = m["w_readout"]
    assert model.in_size == in_size
    return model


def representations(model, X):
    """Raw activations h of every layer (label slot zero) and what each layer hands on."""
    raw = model.forward_layers_readout(X)
    return raw, [train._l2_norm_rows(H) for H in raw]


def spectrum(R):
    """Covariance eigenvalues of the rows of R, descending and normalised to sum to one."""
    lam = np.clip(np.linalg.eigvalsh(np.cov(R, rowvar=False, bias=True))[::-1], 0.0, None)
    return lam / lam.sum()


def effective_rank(lam):
    live = lam[lam > EIG_FLOOR]
    return float(np.exp(-(live * np.log(live)).sum()))


def run(tag: str) -> list:
    """Plot one dataset; return one summary row per (state, layer)."""
    with np.load(os.path.join(train.DATA_DIR, f"{tag}_ff.npz")) as d:
        X = d["X_train"]
    trained = load_trained(tag, X.shape[1])
    init = train.DistanceAwareFFRegressor(X.shape[1], hidden=trained.hidden, seed=train.SEED)

    spectra, raw_ranks = {}, {}
    for name, model in (("trained", trained), ("init", init)):
        raw, handed = representations(model, X)
        spectra[name] = [spectrum(R) for R in handed]
        raw_ranks[name] = [effective_rank(spectrum(H)) for H in raw]

    print(f"\ndataset={tag}  n_train={len(X)}  in_size={X.shape[1]}  hidden={trained.hidden}  "
          f"theta={trained.theta}  (label slot zero-padded)")
    rows = []
    for name in ("trained", "init"):
        for level, lam in enumerate(spectra[name]):
            k90, k99 = (int(np.searchsorted(np.cumsum(lam), q)) + 1 for q in (0.90, 0.99))
            rows.append(dict(method=METHOD, dataset=tag, state=name, layer=level + 1, units=len(lam),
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
    ax1.set_title("(a) normalised covariance spectrum", loc="left", fontsize=9, pad=2)
    ax2.set_xlabel("eigenvalue index $i$")
    ax2.set_ylabel(YLABEL_B)
    ax2.set_ylim(0, 1.02)
    ax2.set_title("(b) cumulative explained variance", loc="left", fontsize=9, pad=2)
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [Line2D([], [], color=c, marker="o", ms=3, label=f"layer {l + 1} ({h} units)")
               for l, (c, h) in enumerate(zip(colors, trained.hidden))]
    handles.append(Line2D([], [], color="0.4", ls=":", lw=1.0, label="untrained (same init)"))
    ax1.legend(handles=handles, loc="upper right", frameon=False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


def main(tag) -> None:
    setup_style()
    tags = ([tag] if tag else
            [os.path.basename(p)[: -len("_ff.npz")]
             for p in sorted(glob.glob(os.path.join(train.DATA_DIR, "*_ff.npz")))])
    rows = [r for t in tags for r in run(t)]
    if not rows:
        raise SystemExit("no dataset found")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=None, help="dataset/output tag (default: all datasets)")
    main(ap.parse_args().tag)
