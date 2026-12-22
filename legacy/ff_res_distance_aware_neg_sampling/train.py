"""
train.py - simultaneous local training of FF-ResMSE (FF-MSE + input skip connections + residual cascade)
=========================================================================================================
Trains ``model.FFResMSERegressor`` on every dataset/output, see ``model.py`` for the algorithm and
``../ff_mse/train.py`` for the baseline it extends.  No layer is ever frozen: all layers and all heads
are trained together in one epoch loop.  Every mini-batch goes up the cascade with the current weights
(nothing is propagated backwards):

  1. the layer's target is the residual ``r_l`` left by the shallower layers' heads (``r_1 = y``),
     rescaled to [0, 1] with its own minimum and range (as FF-MSE does for ``y``; the scaling of layers
     2.. is re-fitted once per epoch because their residuals keep changing),
  2. the layer takes one update on its local MSE ``(mean(h_l) - r_l)^2``, and its linear head one update
     to predict ``r_l`` from the layer's own group goodness,
  3. ``r_{l+1} = r_l - head_l(goodness_l)`` and ``[norm(h_l), clip(x)]`` (input skip connection) become
     the target and the input of layer ``l + 1``.

The prediction is the sum of all layers' head outputs.  Everything that is not one of these two
changes follows FF-MSE one to one: ``data.py`` (byte-identical copy, same split / standardisation /
UJIIndoorLoc protocol), architecture, groups, normalisation, Adam, learning rate, batch size,
number of epochs, seeds, final-epoch weights and no validation split.  Layer 1 sees the same
inputs, targets and mini-batch order as FF-MSE's, so with the same seed it stays identical to it.

Output:
  trained_models/<tag>_forward_forward[_s<seed>].pkl
  results/<tag>_training[_s<seed>].png   (local loss of every layer and of every head)
  performance/                           (FLOPs / memory, base seed only, see perf_tracker.py)

Usage:
    python3 train.py
    python3 train.py --datasets Diabetes,Airfoil --epochs 60 --seeds 5
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import DATASETS, SEED, iter_outputs, seed_list, seed_suffix, split_and_scale, uji_test
from model import NORMS, FFResMSERegressor, default_groups
from perf_tracker import PerfRun, count_flops, peak_bytes

# the hyperparameters below are the ones of ff_mse/train.py: change them there and here together
HIDDEN = (64, 32, 16)
EPOCHS = 200             # epochs of the simultaneous training of all layers and heads
BATCH = 32
LR = 3e-3

MODELS_DIR = "trained_models"
OUT_DIR = "results"
PROJECT = "ff_res_distance_aware_neg_sampling"
MODE = "forward_forward"


def train_one(X, y, dname: str, oname: str, cfg, seed: int = SEED) -> dict:
    X_tr, y_tr, X_te, y_te, _, _ = split_and_scale(X, y, seed, test=uji_test(dname, oname))
    n = len(X_tr)
    batch = min(cfg.batch, n)
    steps = n // batch * cfg.epochs                 # incomplete last batch of an epoch is dropped

    model = FFResMSERegressor(in_size=X_tr.shape[1], hidden=cfg.hidden, groups=cfg.groups,
                              norm=cfg.norm, seed=seed)
    rng = np.random.default_rng(seed + 2)

    arch = (f"{X_tr.shape[1]}->" + "->".join(str(h) for h in cfg.hidden)
            + f"  (x skip into layers 2.., residual cascade, {cfg.norm} norm, "
              f"groups {'/'.join(str(k) for k in model.groups)} -> one linear head per layer, summed, simultaneous local training)")
    print(f"\n  [{dname}/{oname}]  {arch}  |  train={n} test={len(X_te)}")

    perf = PerfRun(PROJECT, dname, oname, MODE, arch, data=(X_tr, y_tr, X_te, y_te))
    k = min(32, n)
    t0 = time.time()

    model.fit_skip_range(X_tr)                      # clip bounds of the skip input: robust training range of x
    a0, skip = model.normalize_input(X_tr), model.skip_input(X_tr)
    model.set_target(0, y_tr)                       # layer 1's target is y itself: fixed [0, 1] scaling
    perf.add("prep", count_flops(model.normalize_input, X_tr[:k]) / k, n)
    perf.add("prep", count_flops(model.skip_input, X_tr[:k]) / k, n)

    step = lambda mdl, ab, sb, yb: mdl.train_batch(ab, sb, yb, cfg.lr)  # noqa: E731
    perf.add("train", count_flops(step, model, a0[:batch], skip[:batch], y_tr[:batch]), steps)  # all layers + heads
    refresh = lambda mdl, ab, sb, yb: mdl.refresh_targets(ab, sb, yb)  # noqa: E731
    perf.add("refresh", count_flops(refresh, model, a0[:k], skip[:k], y_tr[:k]) / k, n * cfg.epochs)  # once per epoch
    peak = {"train_step": peak_bytes(step, model, a0[:batch], skip[:batch], y_tr[:batch])}

    model.train(a0, skip, y_tr, cfg.lr, cfg.epochs, cfg.batch, rng, log_every=max(1, cfg.epochs // 4),
                on_epoch=perf.end_epoch)
    print(f"  -> trained {len(cfg.hidden)} layers + {len(cfg.hidden)} heads simultaneously  "
          "local MSE (train, last epoch) " +
          "  ".join(f"L{i + 1}={h[-1]:.4f}" for i, h in enumerate(model.history["layers"])))

    x1 = X_te[:1]
    infer = count_flops(lambda mdl, xb: mdl.predict(xb), model, x1)
    perf.add("eval", infer, len(X_te))
    peak["inference"] = peak_bytes(lambda mdl, xb: mdl.predict(xb), model, x1)

    train_mse = float(np.mean((model.predict(X_tr) - y_tr) ** 2))
    test_mse = float(np.mean((model.predict(X_te) - y_te) ** 2))
    cum = np.cumsum(model.layer_predictions(X_te), axis=0)       # the network truncated after each layer
    est = [float(np.mean((c - y_te) ** 2)) for c in cum]
    print(f"  -> sum of heads  train MSE={train_mse:.4f}  test MSE={test_mse:.4f}  ({time.time() - t0:.1f}s)")
    print("     test MSE of the cascade truncated after layer l: " +
          "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(est)))

    if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
        perf.finish(model, inference=infer, peak=peak,
                    extra={"epochs_per_layer": cfg.epochs, "n_updates": steps * 2 * len(cfg.hidden),
                           "batch_size": cfg.batch})

    return {"model": model, "arch": arch, "test_mse": test_mse, "layer_test_mse": est}


def save_outputs(res: dict, tag: str, seed: int = SEED) -> None:
    sfx = seed_suffix(seed)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = res["model"]

    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}{sfx}.pkl"), "wb") as f:
        pickle.dump({"model": model, "arch": res["arch"]}, f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"FF-ResMSE (skip connections + residual cascade) - {tag}", fontsize=13, fontweight="bold")
    for level, (hist, head) in enumerate(zip(model.history["layers"], model.history["heads"])):
        ax1.plot(range(1, len(hist) + 1), hist, lw=1.6, label=f"layer {level + 1}  (K={model.groups[level]})")
        ax2.plot(range(1, len(head) + 1), head, lw=1.6, label=f"head {level + 1}")
    for ax, ylabel, title in (
            (ax1, "Local MSE of (mean h - r), residual in [0, 1]", "Per-layer local loss"),
            (ax2, "Head MSE, residual in [0, 1]",
             f"Per-layer linear head on its group goodness   (test MSE of the sum {res['test_mse']:.4f})")):
        ax.set_yscale("log")
        ax.set_xlabel("Epoch (all layers / heads trained simultaneously)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_training{sfx}.png"), dpi=150)
    plt.close(fig)
    print(f"  -> saved: {MODELS_DIR}/{tag}_{MODE}{sfx}.pkl  and  {OUT_DIR}/{tag}_training{sfx}.png")


def main(cfg) -> None:
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None
    groups = cfg.groups or default_groups(len(cfg.hidden))

    print("=" * 66)
    print("  FF-ResMSE - FF-MSE + input skip connections + residual cascade targets")
    print(f"  hidden={cfg.hidden}  groups={groups} (capped at width/2)  norm={cfg.norm}")
    print(f"  epochs={cfg.epochs} (all layers + heads together)  batch={cfg.batch}  lr={cfg.lr} (Adam, constant)")
    print("=" * 66)

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 66}\n  Dataset: {dname}\n{'=' * 66}")
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            tag = f"{dname}_{oname.replace(' ', '_')}"
            for seed in seed_list(cfg.seeds):
                print(f"\n  --- {tag}, seed {seed} ({cfg.seeds} seed(s) in total) ---")
                res = train_one(X, y, dname, oname, cfg, seed)
                save_outputs(res, tag, seed)

    print(f"\n{'=' * 66}\n  Done. Models in {MODELS_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(prog="train",
                                 description="Simultaneous local training of FF-ResMSE (FF-MSE + input skip "
                                             "connections + residual cascade targets).")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names (default: all)")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="epochs of the simultaneous training of all layers and heads")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
                         "its own split (default: 1 = only the base seed)")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    ap.add_argument("--norm", choices=NORMS, default="group",
                    help="normalisation after each ReLU layer (paper appendix A.4): group-wise (default, "
                         "the paper's FF-MSE uses grouped neurons) or batch")
    ap.add_argument("--groups", type=str, default=None,
                    help="comma-separated group count per hidden layer (default: 16,32,64,... "
                         "doubling per layer, capped at half of each layer's width)")
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    cfg.groups = tuple(int(k) for k in cfg.groups.split(",")) if cfg.groups else None
    return cfg


if __name__ == "__main__":
    main(parse_args())
