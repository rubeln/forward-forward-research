"""Figure 5: covariance spectrum of each layer's representation after training, for every dataset.

Dimensional-collapse check: the representation a layer hands to the next one,
layer_norm(relu(z_ctx)), is centred and its covariance eigenvalues are normalised to sum
to one. A collapsed layer shows a few large values followed by a flat tail. Prints (not part
of the figure): effective rank and the number of directions carrying 90 % and 99 % of the
variance. layer_norm subtracts the mean across units, so the all-ones direction always has
eigenvalue zero; eigenvalues below EIG_FLOOR are treated as this null direction (and any
dead-unit directions) and are not shown on the log axis.

No training happens here. Every checkpoint ``trained_models/<tag>_forward_forward[_s<seed>].pkl`` (the model
that train.py selected, for every seed that has one) is loaded and the fit split ``X_train`` of the matching
``data/<tag>_ff[_s<seed>].npz`` (the data that seed's cascade was trained on) is forwarded through all of its
layers with the model's own ``_z_ctx`` / ``next_context``, so the spectra describe exactly the saved model. Seed
42 (SEED) keeps the legacy names; every other seed writes its figure with an extra ``_s<seed>`` suffix and adds its
rows to the summary (column ``seed``, first column). Layers beyond the
selected depth k* are drawn too; k* is printed and written to the summary.

Output: ``fig_rgl_spectrum_<tag>[_s<seed>].pdf`` per dataset and seed, and ``fig_rgl_spectrum_summary.csv`` (one row
per seed, dataset and layer) in ../../plots/ff_residual_goodness_landscape/.
Datasets without a checkpoint in trained_models/ or without a data file are skipped.

Usage (from this folder):  ../../.venv/bin/python fig_spectrum.py [--datasets Diabetes_Progress,Airfoil_Sound_Pressure]
Without --datasets every checkpoint in trained_models/ is processed.
"""

import argparse
import csv
import os
import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# common.py puts the project directory on sys.path, so it must be imported before model
from common import BLUE, FIG_W, GREEN, ORANGE, OUT_DIR, PROJECT, save, setup_style  # isort: skip
import model as _model  # noqa: E402, F401  - required so pickle can resolve the model class
from generate_data import SEED, seed_suffix  # noqa: E402
from model import layer_norm  # noqa: E402

MODELS_DIR = os.path.join(PROJECT, "trained_models")
MODE = "forward_forward"
EIG_FLOOR = 1e-10  # normalised eigenvalues below this are numerical zeros
COLORS = [BLUE, ORANGE, GREEN]


def checkpoint_seeds() -> dict:
    """{tag: sorted seeds} over every ``trained_models/<tag>_forward_forward[_s<seed>].pkl``; the legacy name is SEED."""
    found = {}
    if not os.path.isdir(MODELS_DIR):
        return found
    pat = re.compile(rf"(.+)_{MODE}(?:_s(\d+))?\.pkl")
    for name in os.listdir(MODELS_DIR):
        m = pat.fullmatch(name)
        if m:
            found.setdefault(m.group(1), set()).add(int(m.group(2)) if m.group(2) else SEED)
    return {tag: sorted(seeds) for tag, seeds in sorted(found.items())}


def load_checkpoint(tag, seed):
    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}{seed_suffix(seed)}.pkl"), "rb") as f:
        return pickle.load(f)


def data_path(tag, seed) -> str:
    return os.path.join(PROJECT, "data", f"{tag}_ff{seed_suffix(seed)}.npz")


def representations(net, X):
    """Candidate-free representation each layer hands to the next one, for the inputs X."""
    reps, ctx = [], X
    for level, layer in enumerate(net.layers):
        assert ctx.shape[1] == layer.ctx_dim, (
            f"layer {level + 1}: context has {ctx.shape[1]} features, checkpoint expects {layer.ctx_dim} "
            "(stale checkpoint or wrong data split: retrain with train.py)"
        )
        z_ctx = net._z_ctx(layer, ctx)
        reps.append(layer_norm(np.maximum(0.0, z_ctx)))
        ctx = net.next_context(z_ctx, X)
    return reps


def spectrum(R):
    """Covariance eigenvalues of the rows of R, descending and normalised to sum to one."""
    lam = np.clip(np.linalg.eigvalsh(np.cov(R, rowvar=False, bias=True))[::-1], 0.0, None)
    return lam / lam.sum()


def run(tag: str, seed: int) -> list:
    """Plot one dataset of one seed from its saved checkpoint; return one summary row per layer."""
    bundle = load_checkpoint(tag, seed)
    net, active = bundle["model"], int(bundle["active_depth"])
    with np.load(data_path(tag, seed)) as data:
        X = data["X_train"]
    spectra = [spectrum(R) for R in representations(net, X)]

    rows = []
    print(
        f"\ndataset={tag}  seed={seed}  n_fit={len(X)}  in_size={X.shape[1]}  hidden={list(net.hidden)}  "
        f"layers={len(net.layers)}  selected depth k*={active}"
    )
    for level, lam in enumerate(spectra):
        live = lam[lam > EIG_FLOOR]
        erank = float(np.exp(-(live * np.log(live)).sum()))
        k90, k99 = (int(np.searchsorted(np.cumsum(lam), q)) + 1 for q in (0.90, 0.99))
        null = len(lam) - len(live)
        rows.append(
            {
                "seed": seed,
                "dataset": tag,
                "layer": level + 1,
                "units": len(lam),
                "active_depth": active,
                "effective_rank": round(erank, 3),
                "dims_90": k90,
                "dims_99": k99,
                "top1_share": round(float(lam[0]), 4),
                "null_directions": null,
            }
        )
        print(
            f"[spectrum] layer {level + 1} ({len(lam)} units): effective rank={erank:.2f}  "
            f"dims for 90%={k90}  99%={k99}  largest eigenvalue share={lam[0]:.3f}  "
            f"null directions={null}"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    for level, lam in enumerate(spectra):
        lam = lam[lam > EIG_FLOOR]
        i = np.arange(1, len(lam) + 1)
        label = f"layer {level + 1} ({net.hidden[level]} units)"
        ax1.plot(i, lam, "o-", ms=3, color=COLORS[level % len(COLORS)], label=label)
        ax2.plot(i, np.cumsum(lam), "o-", ms=3, color=COLORS[level % len(COLORS)], label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"eigenvalue index $k$")
    ax1.set_ylabel("Variance share per direction\n" r"$\lambda_k$ (normalized to sum 1, unitless)")
    ax1.set_title("(a) normalized covariance spectrum", loc="left", fontsize=9, pad=2)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="lower left", frameon=False)
    ax2.set_xlabel(r"eigenvalue index $k$")
    ax2.set_ylabel("Cumulative variance share (unitless)")
    ax2.set_ylim(0, 1.02)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_title("(b) cumulative explained variance", loc="left", fontsize=9, pad=2)
    fig.tight_layout()
    print("saved", save(fig, f"fig_rgl_spectrum_{tag}{seed_suffix(seed)}.pdf"))
    return rows


def main(wanted) -> None:
    setup_style()
    rows = []
    for tag, seeds in checkpoint_seeds().items():
        if wanted and tag not in wanted:
            continue
        print(f"[seeds] {tag}: {seeds}")
        for seed in seeds:
            if not os.path.exists(data_path(tag, seed)):
                print(
                    f"[skip] {tag} seed {seed}: no {os.path.basename(data_path(tag, seed))} (run generate_data.py)"
                )
                continue
            rows += run(tag, seed)
    if not rows:
        raise SystemExit(
            "nothing plotted: no matching checkpoint in trained_models/ with a data file"
        )
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "fig_rgl_spectrum_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated dataset/output tags, e.g. Diabetes_Progress (default: all checkpoints)",
    )
    args = ap.parse_args()
    main({d.strip() for d in args.datasets.split(",")} if args.datasets else None)
