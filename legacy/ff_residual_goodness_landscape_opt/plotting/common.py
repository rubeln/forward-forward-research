"""Shared helpers for the thesis figures (plotting and logging only, the model is untouched).

``train_layer_logged`` mirrors ``ResidualGoodnessFF.train_layer`` step by step (same schedule,
same RNG use, same checkpoint rule) and only adds optional logging / snapshots.
``check_equivalence`` verifies that it reproduces ``train_layer`` bit for bit.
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
OUT_DIR = os.path.join(os.path.dirname(PROJECT), "plots")
sys.path.insert(0, PROJECT)

from legacy.ff_residual_goodness_landscape_opt.generate_data import SEED  # noqa: E402
from legacy.ff_residual_goodness_landscape_opt.model import LR_FLOOR, ResidualGoodnessFF  # noqa: E402
from legacy.ff_residual_goodness_landscape_opt.train import advance, freeze_layer  # noqa: E402

TAG = "Diabetes_Progress"
CFG = dict(hidden=(64, 32, 16), n_bumps=16, n_grid=41, sharpness=4.0, weight_decay=1.0,
           epochs=100, batch=32, lr=3e-3, eval_every=5)

# Okabe-Ito palette (colour-blind safe)
BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7")
FIG_W = 6.3


def setup_style() -> None:
    # The local TeX install drops the minus glyph (missing cmsy fonts), so usetex is opt-in via
    # RGL_USETEX=1; by default Computer Modern mathtext gives the LaTeX look without TeX.
    usetex = os.environ.get("RGL_USETEX") == "1" and shutil.which("latex") is not None
    plt.rcParams.update({
        "text.usetex": usetex, "font.family": "serif", "mathtext.fontset": "cm",
        "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42,
        "figure.dpi": 150, "savefig.dpi": 300,    # only matters for raster output (PNG preview); PDFs are vector
    })


def load_data(tag: str = TAG) -> dict:
    with np.load(os.path.join(PROJECT, "data", f"{tag}_ff.npz")) as d:
        return {k: d[k] for k in d.files}


def make_model(data: dict, cfg: dict = CFG) -> ResidualGoodnessFF:
    model = ResidualGoodnessFF(
        in_size=data["X_train"].shape[1], hidden=cfg["hidden"], n_bumps=cfg["n_bumps"],
        n_grid=cfg["n_grid"], sharpness=cfg["sharpness"],
        weight_decay=cfg["weight_decay"], seed=SEED)
    model.set_steps_per_epoch(int(np.ceil(len(data["X_train"]) / cfg["batch"])))
    return model


@dataclass
class Log:
    epochs: list = field(default_factory=list)       # epochs with a validation evaluation
    val_mse: list = field(default_factory=list)
    train_epochs: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)   # mean cross-entropy per sample
    best_epoch: int = 0
    snapshots: dict = field(default_factory=dict)    # name -> (W, b)


def train_layer_logged(model, level, ctx, target, lr, epochs, batch, rng,
                       val=None, eval_every=5, snapshot_epochs=(), log: Log | None = None):
    """Same computation as ``model.train_layer`` plus optional logging and weight snapshots."""
    log = log if log is not None else Log()
    layer = model.layers[level]
    t_all = layer.two_hot(target)
    n = len(target)
    checkpoints = set(model.eval_epochs(epochs, eval_every)) if val is not None else set()
    best = (np.inf, None, 0)
    log.snapshots["init"] = (layer.W.copy(), layer.b.copy())

    for ep in range(1, epochs + 1):
        progress = (ep - 1) / max(1, epochs - 1)
        lr_ep = lr * (LR_FLOOR + (1.0 - LR_FLOOR) * 0.5 * (1.0 + np.cos(np.pi * progress)))
        perm = rng.permutation(n)
        total, n_seen = 0.0, 0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            if len(idx) < 2:
                continue
            loss, grad_W, grad_b, _ = model._local_step(layer, ctx[idx], t_all[idx])
            model._apply(layer, grad_W, grad_b, lr_ep)
            total += loss
            n_seen += len(idx)
        log.train_epochs.append(ep)
        log.train_loss.append(total / max(1, n_seen))
        if ep in snapshot_epochs:
            log.snapshots[f"epoch{ep}"] = (layer.W.copy(), layer.b.copy())
        if ep in checkpoints:
            v = model.layer_mse(level, *val)
            log.epochs.append(ep)
            log.val_mse.append(v)
            if v < best[0]:
                best = (v, (layer.W.copy(), layer.b.copy()), ep)
        if ep == epochs:
            log.snapshots["last"] = (layer.W.copy(), layer.b.copy())

    if best[1] is not None:
        layer.W[...], layer.b[...] = best[1]
        log.best_epoch = best[2]
    log.snapshots["final"] = (layer.W.copy(), layer.b.copy())
    return log


def train_cascade(data: dict, cfg: dict = CFG, n_layers: int = 3, snapshot_epochs=(1,)):
    """Train ``n_layers`` layers like ``train.train_one``; return model, logs and per-layer inputs."""
    model = make_model(data, cfg)
    rng = np.random.default_rng(SEED + 2)
    X_fit, X_val = data["X_train"], data["X_val"]
    ctx, residual = X_fit, data["y_train_pos"].copy()
    ctx_val, residual_val = X_val, data["y_val"].copy()
    logs, state = [], []
    for level in range(n_layers):
        model.add_layer(residual)
        log = train_layer_logged(
            model, level, ctx, residual, cfg["lr"], cfg["epochs"], cfg["batch"], rng,
            val=(ctx_val, residual_val), eval_every=cfg["eval_every"],
            snapshot_epochs=snapshot_epochs)
        logs.append(log)
        state.append(dict(ctx=ctx, residual=residual, ctx_val=ctx_val, residual_val=residual_val))
        residual, ctx = freeze_layer(model, level, ctx, residual, X_fit)
        if level + 1 < n_layers:
            residual_val, ctx_val = advance(model, level, ctx_val, residual_val, X_val)
    return model, logs, state


def check_equivalence(data: dict, cfg: dict = CFG, epochs: int = 3) -> float:
    """Max |parameter difference| between ``train_layer`` and ``train_layer_logged`` (must be 0)."""
    a, b = make_model(data, cfg), make_model(data, cfg)
    for m in (a, b):
        m.add_layer(data["y_train_pos"])
    val = (data["X_val"], data["y_val"])
    a.train_layer(0, data["X_train"], data["y_train_pos"], cfg["lr"], epochs, cfg["batch"],
                  np.random.default_rng(7), log_every=10 ** 6, val=val, eval_every=2)
    train_layer_logged(b, 0, data["X_train"], data["y_train_pos"], cfg["lr"], epochs,
                       cfg["batch"], np.random.default_rng(7), val=val, eval_every=2)
    return float(max(np.abs(a.layers[0].W - b.layers[0].W).max(),
                     np.abs(a.layers[0].b - b.layers[0].b).max()))


def set_weights(layer, snap) -> None:
    layer.W[...], layer.b[...] = snap[0], snap[1]


def save(fig, name: str) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
