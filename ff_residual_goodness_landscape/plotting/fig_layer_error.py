"""Error over layers of the Residual Goodness Landscape FF regressor (fit / test), for the RGL variants.

Loads the checkpoints ``trained_models/<dname>_<oname>_<mode>[_s<seed>].pkl`` (no training) and recomputes,
for each seed that has a checkpoint, the fit / test split of that seed's training run: seeded 80/20 split, the fit set
is the whole 80 % training portion (the model is not fitted on a validation holdout, see train.py). Seed 42 (SEED) keeps
the legacy file names;
every other seed writes its figures with an extra ``_s<seed>`` suffix before the extension and adds its rows to
summary.csv (column ``seed``, first column). The main model is a residual
cascade whose prediction is the sum of the per-layer predictions, so the error at layer l is the
MSE (standardised target) of the cascade truncated after layer l, via ``depth_profile``. Layer 0
is the training-mean predictor (the mean of the training portion's target),
i.e. the MSE before any layer contributed.
The layer count the checkpoint uses at inference is marked.

Variants (``--variants``, default all four; see ``common.VARIANT_NAMES``):

    rgl                FF-RGL              mode ``forward_forward``
    noskip             FF-RGL-NoSkip       mode ``forward_forward_noskip``
    noresidual         FF-RGL-NoResidual   mode ``forward_forward_noresidual``
    noresidual_noskip  FF-RGL-Core         mode ``forward_forward_noresidual_noskip``

``depth_profile`` follows each variant's own readout: the sum of the layer readouts for FF-RGL / FF-RGL-NoSkip, the
mean of the first k layer readouts for FF-RGL-NoResidual / FF-RGL-Core (every layer there predicts y itself; a
checkpoint trained with ``--noresidual-readout last`` uses the k-th readout alone). The variants share the data
split of the main method.

Usage (from this folder):  ../../.venv/bin/python fig_layer_error.py [--datasets Diabetes,Airfoil]
                                                                     [--variants rgl,noskip,noresidual,noresidual_noskip]
Output, per variant: <dname>_<oname>[_s<seed>].pdf, collective_<mode>[_s<seed>].pdf, overlay_<mode>[_s<seed>].pdf and
summary.csv. The main method writes to ../../plots/layer_error_ff_residual_goodness_landscape/ (where the thesis
scripts read it), the ablations to its sub-directories ``rgl_noskip/``, ``rgl_noresidual/`` and ``rgl_core/``.
The project directory is put on sys.path and the checkpoints are read from its trained_models/, so the working
directory does not matter. Datasets / outputs / variants without a checkpoint in trained_models/ are skipped.

Notation follows the thesis symbol list: y-hat^(k) is the cascade truncated after layer k, k* the selected
number of active layers, D_fit the fit set.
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
from common import (  # isort: skip
    BLUE,
    FIG_W,
    ORANGE,
    PROJECT,
    VARIANTS_HELP,
    Variant,
    parse_variants,
    setup_style,
)
import model as _model  # noqa: E402, F401  - required so pickle can resolve the model class
from generate_data import DATASETS, SEED, iter_outputs, seed_suffix, split_and_scale, uji_test  # noqa: E402

MODELS_DIR = os.path.join(PROJECT, "trained_models")
OUT_DIR = os.path.join(
    os.path.dirname(PROJECT), "plots", f"layer_error_{os.path.basename(PROJECT)}"
)
# (split, colour, linestyle, marker, legend label); the last is the thesis name of the set
SPLITS = (
    ("fit", BLUE, "-", "o", r"fit $\mathcal{D}_{\mathrm{fit}}$"),
    ("test", ORANGE, "--", "s", "test"),
)
TITLE = "FF-RGL"  # the variants append their suffix, see Variant.label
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
# Every font size of this figure (titles, labels, ticks, legends) is multiplied by FONT_SCALE.
FONT_SCALE = 1.3
_RC_FONT_KEYS = ("font.size", "axes.labelsize", "legend.fontsize", "xtick.labelsize", "ytick.labelsize")


def fs(size: float) -> float:
    """A font size of this figure, scaled by FONT_SCALE."""
    return size * FONT_SCALE


def scale_fonts() -> None:
    """Scale the rc font sizes by FONT_SCALE; call after setup_style()."""
    plt.rcParams.update({k: plt.rcParams[k] * FONT_SCALE for k in _RC_FONT_KEYS})


def checkpoint_seeds(tag: str, mode: str) -> list:
    """Seeds with a checkpoint ``trained_models/<tag>_<mode>[_s<seed>].pkl``; the legacy name is SEED.

    The pattern is anchored on the whole file name, so the main method's mode ``forward_forward`` does not pick up
    the checkpoints of its ablations (``forward_forward_noskip`` ...)."""
    if not os.path.isdir(MODELS_DIR):
        return []
    pat = re.compile(rf"{re.escape(tag)}_{re.escape(mode)}(?:_s(\d+))?\.pkl")
    seeds = set()
    for name in os.listdir(MODELS_DIR):
        m = pat.fullmatch(name)
        if m:
            seeds.add(int(m.group(1)) if m.group(1) else SEED)
    return sorted(seeds)


def load_checkpoint(tag: str, seed: int, mode: str):
    path = os.path.join(MODELS_DIR, f"{tag}_{mode}{seed_suffix(seed)}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def fit_test(X, y, seed: int, test=None) -> dict:
    """The fit / test split of the training run of ``seed`` (standardised data); fit = whole training portion."""
    X_tr, y_tr, X_te, y_te = split_and_scale(X, y, seed, test=test)[:4]
    return {"fit": (X_tr, y_tr), "test": (X_te, y_te)}


def run(variant: Variant, dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output of one variant for every seed with a checkpoint; one summary row per (seed, split, layer)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    seeds = checkpoint_seeds(tag, variant.mode)
    if not seeds:
        print(f"[skip] {variant.label()} {tag}: no checkpoint {MODELS_DIR}/{tag}_{variant.mode}[_s<seed>].pkl")
        return []
    print(f"[seeds] {variant.label()} {tag}: {seeds}")
    rows = []
    for seed in seeds:
        rows += run_seed(variant, dname, oname, X_all, y_all, seed)
    return rows


def run_seed(variant: Variant, dname, oname, X_all, y_all, seed) -> list:
    """Plot one dataset/output of one seed of one variant; return one summary row per (split, layer)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    bundle = load_checkpoint(tag, seed, variant.mode)
    if bundle is None:
        print(
            f"[skip] {variant.label()} {tag} seed {seed}: "
            f"no checkpoint {MODELS_DIR}/{tag}_{variant.mode}{seed_suffix(seed)}.pkl"
        )
        return []
    net, active = bundle["model"], int(bundle["active_depth"])
    splits = fit_test(X_all, y_all, seed, test=uji_test(dname, oname))
    n_layers = len(net.layers)
    print(
        f"\nvariant={variant.label()}  dataset={tag}  seed={seed}  "
        + "  ".join(f"n_{k}={len(v[0])}" for k, v in splits.items())
        + f"  layers={n_layers}  active depth={active}"
    )

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    x = np.arange(n_layers + 1)
    rows = []
    # UJI's target is min-max scaled, so zero is the training minimum, not the training mean
    mu = float(np.mean(splits["fit"][1]))
    for name, color, ls, marker, label in SPLITS:
        X, y = splits[name]
        mse = np.concatenate(([float(np.mean((y - mu) ** 2))], net.depth_profile(X, y)))
        ax.plot(x, mse, color=color, ls=ls, marker=marker, ms=3, label=label)
        for layer, v in enumerate(mse):
            rows.append(
                {
                    "seed": seed,
                    "method": variant.mode,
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
    ax.set_title(
        f"{tag.replace('_', ' ')}: error over layers" + ("" if variant.key == "rgl" else f" ({variant.label(TITLE)})"),
        loc="left",
        fontsize=fs(9),
        pad=2,
    )
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    out_dir = variant.out_dir(OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{tag}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


def plot_overview(variant: Variant, rows) -> None:
    """Per seed: see plot_overview_seed."""
    for seed in dict.fromkeys(r["seed"] for r in rows):
        plot_overview_seed(variant, [r for r in rows if r["seed"] == seed], seed)


def plot_overview_seed(variant: Variant, rows, seed) -> None:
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
    title = variant.label(TITLE)
    out_dir = variant.out_dir(OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    nrow = -(-len(tags) // COLLECTIVE_COLS)
    fig, axes = plt.subplots(
        nrow, COLLECTIVE_COLS, figsize=(COLLECTIVE_W, 1.9 * nrow + 0.5), squeeze=False
    )
    for ax, tag in zip(axes.flat, tags, strict=False):
        for name, color, ls, marker, label in SPLITS:
            ax.plot(x, series[tag, name], color=color, ls=ls, marker=marker, ms=2.5, label=label)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(tag.replace("_", " "), fontsize=fs(7), pad=2)
        ax.tick_params(labelsize=fs(6))
    for ax in axes.flat[len(tags) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"MSE of $\hat{y}^{(k)}$ (standardized)", fontsize=fs(7))
    for idx, ax in enumerate(axes.flat[: len(tags)]):
        if idx + COLLECTIVE_COLS >= len(tags):  # lowest visible panel of its column
            ax.set_xlabel(r"layers $k$", fontsize=fs(7))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0)
    )
    fig.suptitle(
        f"{title}: error over layers, all datasets ($k=0$: training mean)", fontsize=fs(9), y=0.995
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(out_dir, f"collective_{variant.mode}{seed_suffix(seed)}.pdf")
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
        f"{title}: relative error over layers, all datasets", loc="left", fontsize=fs(8), pad=2
    )
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--")]
    labels += ["fit", "test"]
    ax.legend(
        handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=fs(6.5)
    )
    fig.tight_layout()
    path = os.path.join(out_dir, f"overlay_{variant.mode}{seed_suffix(seed)}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))


def main(wanted, variants) -> None:
    setup_style()
    scale_fonts()
    rows = {variant.key: [] for variant in variants}
    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        X, Y = loader()  # loaded once, shared by all variants
        for y, oname in iter_outputs(Y, onames):
            for variant in variants:
                rows[variant.key] += run(variant, dname, oname, X, y)
    plotted = []
    for variant in variants:
        v_rows = rows[variant.key]
        if not v_rows:
            print(f"[skip] {variant.label(TITLE)}: no matching checkpoint {variant.mode}[_s<seed>].pkl")
            continue
        out_dir = variant.out_dir(OUT_DIR)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "summary.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(v_rows[0]))
            w.writeheader()
            w.writerows(v_rows)
        print("saved", os.path.normpath(path))
        plot_overview(variant, v_rows)
        plotted.append(variant.key)
    if not plotted:
        raise SystemExit("nothing plotted: no matching dataset with checkpoints")
    print(f"\n[done] variants plotted: {plotted}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--datasets", type=str, default=None, help="comma-separated dataset names (default: all)"
    )
    ap.add_argument("--variants", type=str, default=None, help=VARIANTS_HELP)
    args = ap.parse_args()
    main(
        {d.strip() for d in args.datasets.split(",")} if args.datasets else None,
        parse_variants(args.variants),
    )
