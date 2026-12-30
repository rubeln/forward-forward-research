"""Figure 5: covariance spectrum of each layer's representation after training, for every dataset and RGL variant.

Dimensional-collapse check: the representation a layer hands to the next one,
layer_norm(relu(z_ctx)), is centred and its covariance eigenvalues are normalised to sum
to one. A collapsed layer shows a few large values followed by a flat tail. Prints (not part
of the figure): effective rank and the number of directions carrying 90 % and 99 % of the
variance. layer_norm subtracts the mean across units, so the all-ones direction always has
eigenvalue zero; eigenvalues below EIG_FLOOR are treated as this null direction (and any
dead-unit directions) and are not shown on the log axis.

Variants (``--variants``, default all four; see ``common.VARIANT_NAMES``):

    rgl                RGL              checkpoints ``<tag>_forward_forward[_s<seed>].pkl``
    noskip             RGL-NoSkip       ``<tag>_forward_forward_noskip[_s<seed>].pkl``
    noresidual         RGL-NoResidual   ``<tag>_forward_forward_noresidual[_s<seed>].pkl``
    noresidual_noskip  RGL-Core         ``<tag>_forward_forward_noresidual_noskip[_s<seed>].pkl``

No training happens here. Every checkpoint (the model that train.py selected, for every seed that has one) is
loaded and the fit split ``X_train`` of the matching ``data/<tag>_ff[_s<seed>].npz`` (the variants share the data
files of the main method) is forwarded through all of its layers with the model's own ``_z_ctx`` /
``next_context``, so the spectra describe exactly the saved model (for RGL-NoSkip / RGL-Core ``next_context``
hands on the layer output without the raw input). Seed 42 (SEED) keeps the legacy names; every other seed writes
its figure with an extra ``_s<seed>`` suffix and adds its rows to the summary (column ``seed``, first column).
Layers beyond the selected depth k* are drawn too; k* is printed and written to the summary.

Output, per variant: ``fig_rgl_spectrum_<tag>[_s<seed>].pdf`` per dataset and seed, and
``fig_rgl_spectrum_summary.csv`` (one row per seed, dataset and layer, same columns for every variant).
The main method writes to ../../plots/ff_residual_goodness_landscape/ (the location the thesis scripts read);
the ablations write to its sub-directories ``rgl_noskip/``, ``rgl_noresidual/`` and ``rgl_core/``.
Datasets without a checkpoint in trained_models/ or without a data file are skipped, and so are variants
without any checkpoint.

Usage (from this folder):
    ../../.venv/bin/python fig_spectrum.py [--datasets Diabetes_Progress,Airfoil_Sound_Pressure]
                                           [--variants rgl,noskip,noresidual,noresidual_noskip]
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
from common import (  # isort: skip
    BLUE,
    FIG_W,
    GREEN,
    ORANGE,
    OUT_DIR,
    PROJECT,
    VARIANTS_HELP,
    Variant,
    parse_variants,
    save,
    setup_style,
)
import model as _model  # noqa: E402, F401  - required so pickle can resolve the model class
from generate_data import SEED, seed_suffix  # noqa: E402
from model import layer_norm  # noqa: E402

MODELS_DIR = os.path.join(PROJECT, "trained_models")
MODE = "forward_forward"  # the main method; fig_spectrum_init.py relies on this default
EIG_FLOOR = 1e-10  # normalised eigenvalues below this are numerical zeros
COLORS = [BLUE, ORANGE, GREEN]


def checkpoint_seeds(mode: str = MODE) -> dict:
    """{tag: sorted seeds} over every ``trained_models/<tag>_<mode>[_s<seed>].pkl``; the legacy name is SEED.

    The pattern is anchored on the whole file name, so the main method's mode ``forward_forward`` does not pick up
    the checkpoints of its ablations (``forward_forward_noskip`` ...)."""
    found = {}
    if not os.path.isdir(MODELS_DIR):
        return found
    pat = re.compile(rf"(.+)_{re.escape(mode)}(?:_s(\d+))?\.pkl")
    for name in os.listdir(MODELS_DIR):
        m = pat.fullmatch(name)
        if m:
            found.setdefault(m.group(1), set()).add(int(m.group(2)) if m.group(2) else SEED)
    return {tag: sorted(seeds) for tag, seeds in sorted(found.items())}


def load_checkpoint(tag, seed, mode=MODE):
    with open(os.path.join(MODELS_DIR, f"{tag}_{mode}{seed_suffix(seed)}.pkl"), "rb") as f:
        return pickle.load(f)


def data_path(tag, seed) -> str:
    return os.path.join(PROJECT, "data", f"{tag}_ff{seed_suffix(seed)}.npz")


def representations(net, X):
    """Representation each layer hands to the next one (layer-normalised expected activation), for the inputs X."""
    reps, ctx = [], X
    for level, layer in enumerate(net.layers):
        assert ctx.shape[1] == layer.ctx_dim, (
            f"layer {level + 1}: context has {ctx.shape[1]} features, checkpoint expects {layer.ctx_dim} "
            "(stale checkpoint or wrong data split: retrain with train.py)"
        )
        z_ctx = net._z_ctx(layer, ctx)
        abar = net.expected_activation(level, z_ctx, net.candidate_probs(level, z_ctx))
        reps.append(layer_norm(abar))
        ctx = net.next_context(abar, X)
    return reps


def spectrum(R):
    """Covariance eigenvalues of the rows of R, descending and normalised to sum to one."""
    lam = np.clip(np.linalg.eigvalsh(np.cov(R, rowvar=False, bias=True))[::-1], 0.0, None)
    return lam / lam.sum()


def run(tag: str, seed: int, variant: Variant, out_dir: str) -> list:
    """Plot one dataset of one seed of one variant from its saved checkpoint; return one summary row per layer."""
    bundle = load_checkpoint(tag, seed, variant.mode)
    net, active = bundle["model"], int(bundle["active_depth"])
    with np.load(data_path(tag, seed)) as data:
        X = data["X_train"]
    spectra = [spectrum(R) for R in representations(net, X)]

    rows = []
    print(
        f"\nvariant={variant.label()}  dataset={tag}  seed={seed}  n_fit={len(X)}  in_size={X.shape[1]}  "
        f"hidden={list(net.hidden)}  layers={len(net.layers)}  selected depth k*={active}"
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
    ax1.set_title(f"(a) {variant.label()} normalized covariance spectrum", loc="left", fontsize=9, pad=2)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="lower left", frameon=False)
    ax2.set_xlabel(r"eigenvalue index $k$")
    ax2.set_ylabel("Cumulative variance share (unitless)")
    ax2.set_ylim(0, 1.02)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_title(f"(b) {variant.label()} cumulative explained variance", loc="left", fontsize=9, pad=2)
    fig.tight_layout()
    print("saved", save(fig, f"fig_rgl_spectrum_{tag}{seed_suffix(seed)}.pdf", out_dir))
    return rows


def run_variant(variant: Variant, wanted) -> list:
    """Every dataset and seed of one variant; writes its summary CSV and returns its rows (empty: nothing found)."""
    out_dir = variant.out_dir(OUT_DIR)
    rows = []
    for tag, seeds in checkpoint_seeds(variant.mode).items():
        if wanted and tag not in wanted:
            continue
        print(f"[seeds] {variant.label()} {tag}: {seeds}")
        for seed in seeds:
            if not os.path.exists(data_path(tag, seed)):
                print(
                    f"[skip] {variant.label()} {tag} seed {seed}: no {os.path.basename(data_path(tag, seed))} "
                    "(run generate_data.py)"
                )
                continue
            rows += run(tag, seed, variant, out_dir)
    if not rows:
        print(f"[skip] {variant.label()}: no matching checkpoint {variant.mode}[_s<seed>].pkl with a data file")
        return rows
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "fig_rgl_spectrum_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))
    return rows


def main(wanted, variants) -> None:
    setup_style()
    plotted = [variant.key for variant in variants if run_variant(variant, wanted)]
    if not plotted:
        raise SystemExit(
            "nothing plotted: no matching checkpoint in trained_models/ with a data file"
        )
    print(f"\n[done] variants plotted: {plotted}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated dataset/output tags, e.g. Diabetes_Progress (default: all checkpoints)",
    )
    ap.add_argument("--variants", type=str, default=None, help=VARIANTS_HELP)
    args = ap.parse_args()
    main(
        {d.strip() for d in args.datasets.split(",")} if args.datasets else None,
        parse_variants(args.variants),
    )
