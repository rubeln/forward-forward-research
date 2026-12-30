"""Shared helpers for the thesis figures (plotting and logging only, the model is untouched).

``train_cascade`` runs the same simultaneous training loop as ``train.train_one`` (``model.train_epoch``)
and only adds logging of the per-epoch loss and weight snapshots.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
OUT_DIR = os.path.join(os.path.dirname(PROJECT), "plots", os.path.basename(PROJECT))
sys.path.insert(0, PROJECT)

from generate_data import SEED  # noqa: E402
from model import VARIANTS, ResidualGoodnessFF, cosine_lr, variant_mode  # noqa: E402

# Thesis name of every model variant (``model.VARIANTS`` key) -> (label suffix, output sub-directory).
# The main method keeps the legacy output location (sub-directory ""), because downstream scripts
# (fig_depth_collapse.py, fig_layer1_share.py, thesis_*.py) read its files from there.
# RGL-Core is the bridge ablation without residual targets and without skip connections.
VARIANT_NAMES = {
    "rgl": ("", ""),
    "noskip": ("-NoSkip", "rgl_noskip"),
    "noresidual": ("-NoResidual", "rgl_noresidual"),
    "noresidual_noskip": ("-Core", "rgl_core"),
}
assert set(VARIANT_NAMES) == set(VARIANTS), "VARIANT_NAMES must cover model.VARIANTS"


@dataclass(frozen=True)
class Variant:
    """One RGL variant: which checkpoints to load (``mode``) and where its figures go."""

    key: str  # model.VARIANTS key

    @property
    def mode(self) -> str:
        """Checkpoint / metrics file-name suffix, e.g. ``forward_forward_noskip``."""
        return variant_mode(self.key)

    def label(self, prefix: str = "RGL") -> str:
        """Thesis name, e.g. ``RGL-Core`` (``FF-RGL-Core`` with ``prefix="FF-RGL"``)."""
        return prefix + VARIANT_NAMES[self.key][0]

    def out_dir(self, base: str) -> str:
        """``base`` for the main method, ``base/<rgl_noskip|rgl_noresidual|rgl_core>`` for the ablations."""
        return os.path.join(base, VARIANT_NAMES[self.key][1])


def parse_variants(arg: str | None) -> list:
    """``--variants`` value (comma-separated ``model.VARIANTS`` keys; default: all four) -> list of Variant."""
    keys = [k.strip() for k in arg.split(",") if k.strip()] if arg else list(VARIANT_NAMES)
    bad = [k for k in keys if k not in VARIANT_NAMES]
    if bad:
        raise SystemExit(f"unknown variant(s) {bad}; choices: {list(VARIANT_NAMES)}")
    return [Variant(k) for k in keys]


VARIANTS_HELP = (
    "comma-separated model variants (default: all): "
    + ", ".join(f"{k} = RGL{v[0]}" for k, v in VARIANT_NAMES.items())
)

TAG = "Diabetes_Progress"
CFG = {
    "hidden": (64, 32, 16),
    "n_bumps": 16,
    "n_grid": 41,
    "sharpness": 4.0,
    "epochs": 100,
    "batch": 32,
    "lr": 3e-3,
}

# Okabe-Ito palette (colour-blind safe)
BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#56B4E9",
    "#CC79A7",
)
FIG_W = 6.3


def setup_style() -> None:
    # The local TeX install drops the minus glyph (missing cmsy fonts), so usetex is opt-in via
    # RGL_USETEX=1; by default Computer Modern mathtext gives the LaTeX look without TeX.
    usetex = os.environ.get("RGL_USETEX") == "1" and shutil.which("latex") is not None
    plt.rcParams.update(
        {
            "text.usetex": usetex,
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
            "figure.dpi": 150,
            "savefig.dpi": 300,  # only matters for raster output (PNG preview); PDFs are vector
        }
    )


def load_data(tag: str = TAG) -> dict:
    with np.load(os.path.join(PROJECT, "data", f"{tag}_ff.npz")) as d:
        return {k: d[k] for k in d.files}


def make_model(data: dict, cfg: dict = CFG) -> ResidualGoodnessFF:
    return ResidualGoodnessFF(
        in_size=data["X_train"].shape[1],
        hidden=cfg["hidden"],
        n_bumps=cfg["n_bumps"],
        n_grid=cfg["n_grid"],
        sharpness=cfg["sharpness"],
        seed=SEED,
    )


@dataclass
class Log:
    train_epochs: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)  # mean cross-entropy per sample
    snapshots: dict = field(default_factory=dict)  # name -> (W, b)


def snapshot(layer) -> tuple:
    return layer.W.copy(), layer.b.copy()


def train_cascade(data: dict, cfg: dict = CFG, n_layers: int = 3, snapshot_epochs=(1,)):
    """Train ``n_layers`` layers simultaneously like ``train.train_one`` (same RNG, same epoch loop,
    ``model.train_epoch``) and log the per-epoch loss and weight snapshots of every layer.

    Returns the model, one ``Log`` per layer and, per layer, the context and residual target that the
    fit set has under the final weights (``state``)."""
    model = make_model(data, cfg)
    rng = np.random.default_rng(SEED + 2)
    X_fit, y_fit = data["X_train"], data["y_train_pos"]
    model.init_layers(X_fit, y_fit, n_layers)
    logs = [Log() for _ in range(n_layers)]
    for layer, log in zip(model.layers, logs, strict=False):
        log.snapshots["init"] = snapshot(layer)

    for ep in range(1, cfg["epochs"] + 1):
        loss = model.train_epoch(
            X_fit, y_fit, cosine_lr(ep - 1, cfg["epochs"], cfg["lr"]), cfg["batch"], rng
        )
        for layer, log, value in zip(model.layers, logs, loss, strict=False):
            log.train_epochs.append(ep)
            log.train_loss.append(float(value))
            if ep in snapshot_epochs:
                log.snapshots[f"epoch{ep}"] = snapshot(layer)
            if ep == cfg["epochs"]:
                log.snapshots["last"] = snapshot(layer)
    for layer, log in zip(model.layers, logs, strict=False):
        log.snapshots["final"] = snapshot(layer)

    state = [
        {"ctx": ctx, "residual": residual} for ctx, residual in model.cascade_targets(X_fit, y_fit)
    ]
    return model, logs, state


def set_weights(layer, snap) -> None:
    layer.W[...], layer.b[...] = snap


def save(fig, name: str, out_dir: str = OUT_DIR) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
