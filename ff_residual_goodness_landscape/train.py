"""
train.py - greedy layer-wise Forward-Forward training
=====================================================
Script #2 of 3.  Reads the ``data/<tag>_ff.npz`` files written by
``generate_data.py`` and trains ``model.ResidualGoodnessFF`` one layer at a
time: train layer ``l`` on its goodness objective, freeze it, read out its
prediction by maximising the goodness over candidate values, subtract it from
the target to get the next layer's residual, draw fresh negatives around that
residual, continue.  Nothing is propagated backwards.

The cascade depth used at inference is picked on the validation split that
``generate_data.py`` carved out of the training data.

Output:
  trained_models/<tag>_forward_forward.pkl
  results/<tag>_training.png   (goodness landscape of layer 1 + depth profile)

Usage:
    python3 train.py
    python3 train.py --datasets Diabetes,Airfoil --epochs 60
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_data import DATA_DIR, SEED, make_negatives
from model import ResidualGoodnessFF

HIDDEN = (64, 32, 16)
EPOCHS = 100             # per layer
BATCH = 32
LR = 3e-3
N_BUMPS = 16
N_GRID = 41
SHARPNESS = 4.0          # slope of the goodness logistic around theta
WEIGHT_DECAY = 1.0       # per epoch
THETA_MOMENTUM = 0.98

MODELS_DIR = "trained_models"
OUT_DIR = "results"
MODE = "forward_forward"


def train_one(data, tag: str, cfg) -> dict:
    X_fit = data["X_train"]
    y_fit = data["y_train_pos"]
    y_neg = data["y_train_neg"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]

    model = ResidualGoodnessFF(
        in_size=X_fit.shape[1], hidden=cfg.hidden, n_bumps=cfg.n_bumps,
        n_grid=cfg.n_grid, theta_momentum=cfg.theta_momentum, sharpness=cfg.sharpness,
        weight_decay=cfg.weight_decay, seed=SEED)
    model.set_steps_per_epoch(int(np.ceil(len(X_fit) / cfg.batch)))
    rng = np.random.default_rng(SEED + 2)

    arch = f"{X_fit.shape[1]}(+{cfg.n_bumps} bumps)->" + "->".join(str(h) for h in cfg.hidden)
    print(f"\n  [{tag}]  {arch}  |  fit={len(X_fit)} val={len(X_val)} test={len(X_te)}")

    ctx, residual, negatives = X_fit, y_fit.copy(), y_neg
    t0 = time.time()
    for level in range(len(cfg.hidden)):
        scale = float(residual.std() + 1e-8)
        layer = model.add_layer(scale)
        model.train_layer(level, ctx, residual, negatives, cfg.lr, cfg.epochs,
                          cfg.batch, rng, log_every=max(1, cfg.epochs // 4))

        z_ctx = model._z_ctx(layer, ctx)
        raw = model.readout(level, z_ctx)
        model.calibrate(layer, raw, residual)
        residual = residual - (layer.gain * raw + layer.offset)
        ctx = model.next_context(layer, z_ctx, X_fit)
        negatives = make_negatives(residual, float(residual.std() + 1e-8), rng)
        print(f"  -> Layer {level + 1} frozen  gain={layer.gain:.3f}  offset={layer.offset:+.3f}"
              f"  residual MSE (train)={float(np.mean(residual ** 2)):.4f}")

    depth = model.select_depth(X_val, y_val)
    profile = model.depth_profile(X_te, y_te)
    test_mse = float(np.mean((model.predict(X_te) - y_te) ** 2))
    print(f"  -> active depth {depth}/{len(cfg.hidden)}  val MSE={model.depth_profile(X_val, y_val)[depth - 1]:.4f}"
          f"  test MSE={test_mse:.4f}  ({time.time() - t0:.1f}s)")
    print("     cumulative test MSE after layer: " +
          "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(profile)))

    return {"model": model, "profile": profile, "arch": arch,
            "active_depth": depth, "test_mse": test_mse,
            "X_val": X_val, "y_val": y_val}


def save_outputs(res: dict, tag: str) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = res["model"]

    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}.pkl"), "wb") as f:
        pickle.dump({"model": model, "arch": res["arch"],
                     "active_depth": res["active_depth"]}, f)

    X_val, y_val = res["X_val"], res["y_val"]
    show = min(5, len(X_val))
    layer = model.layers[0]
    goodness = model.goodness_grid(0, model._z_ctx(layer, X_val[:show]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Residual Goodness Landscape - {tag}", fontsize=13, fontweight="bold")
    for i in range(show):
        line, = ax1.plot(layer.grid, goodness[i], lw=1.5, alpha=0.9)
        ax1.axvline(y_val[i], color=line.get_color(), ls=":", lw=1.2)
    ax1.set_xlabel("Kandidatenwert (standardisiert)")
    ax1.set_ylabel("Goodness  mean(h^2)")
    ax1.set_title("Layer 1: Goodness ueber Kandidaten\n(gepunktet: wahrer Wert)", fontsize=10)
    ax1.grid(True, alpha=0.3)

    depth = np.arange(1, len(res["profile"]) + 1)
    ax2.plot(depth, res["profile"], "o-", color="#06d6a0", lw=1.8)
    ax2.axvline(res["active_depth"], color="gray", lw=1.0, alpha=0.7)
    ax2.set_xticks(depth)
    ax2.set_xlabel("Kaskade abgeschnitten nach Layer")
    ax2.set_ylabel("Test-MSE (standardisiert)")
    ax2.set_title(f"Residual-Kaskade  (aktive Tiefe: {res['active_depth']})", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_training.png"), dpi=150)
    plt.close(fig)
    print(f"  -> gespeichert: {MODELS_DIR}/{tag}_{MODE}.pkl  und  {OUT_DIR}/{tag}_training.png")


def main(cfg) -> None:
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "*_ff.npz")))
    if not paths:
        raise FileNotFoundError(f"No *_ff.npz in {DATA_DIR}/ - run generate_data.py first")
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None

    print("=" * 66)
    print("  Forward-Forward regression - residual goodness landscape")
    print(f"  hidden={cfg.hidden}  bumps={cfg.n_bumps}  grid={cfg.n_grid}")
    print(f"  epochs/layer={cfg.epochs}  batch={cfg.batch}  lr={cfg.lr}  "
          f"sharpness={cfg.sharpness}  weight_decay={cfg.weight_decay}/epoch")
    print("=" * 66)

    for path in paths:
        tag = os.path.basename(path)[: -len("_ff.npz")]
        if wanted and not any(tag.startswith(d) for d in wanted):
            continue
        print(f"\n{'=' * 66}\n  Dataset: {tag}\n{'=' * 66}")
        with np.load(path) as data:
            res = train_one(data, tag, cfg)
        save_outputs(res, tag)

    print(f"\n{'=' * 66}\n  Fertig. Modelle in {MODELS_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(prog="train",
                                 description="Greedy layer-wise FF training of the cascade.")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset/output tags (default: all)")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="epochs per layer")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--n-bumps", type=int, default=N_BUMPS,
                    help="width of the Gaussian population code of the candidate value")
    ap.add_argument("--n-grid", type=int, default=N_GRID,
                    help="number of candidate values scored at inference")
    ap.add_argument("--theta-momentum", type=float, default=THETA_MOMENTUM,
                    help="EMA momentum of the self-calibrating goodness threshold")
    ap.add_argument("--sharpness", type=float, default=SHARPNESS,
                    help="slope of the logistic goodness loss around theta")
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    return cfg


if __name__ == "__main__":
    main(parse_args())
