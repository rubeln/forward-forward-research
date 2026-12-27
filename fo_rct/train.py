"""
train.py - online training of FO-RCT (Forward-Once + input skip connections + residual cascade targets)
=======================================================================================================
Trains ``model.FORCTRegressor`` on every dataset/output, see ``model.py`` for the algorithm and
``../fo_basic/forward_once_regression_multiple.py`` (``forward_once`` mode) for the baseline it extends.  Like
there, one sample per update, a fresh random permutation every epoch, all layers (and here all heads) are
updated together, nothing is frozen and nothing is propagated backwards.  For every sample, going up the cascade:

  1. layer ``l``'s target is the residual ``r_l`` left by the shallower layers' heads (``r_1 = y``),
  2. the layer takes the Forward-Once goodness update with the error ``e_l = yhat_l - r_l`` and its linear head
     the clipped delta rule with the same error,
  3. ``r_{l+1} = r_l - yhat_l`` and ``[bias_norm(h_l), bias_norm(x)]`` (input skip connection) become the
     target and the input of layer ``l + 1``.

The prediction is the sum of all layers' head outputs.  Everything that is not one of these two changes follows
fo_basic's ``forward_once`` mode: the data protocol (``data.py``: same split / standardisation / UJIIndoorLoc
protocol), architecture 64-32-16, learning rates, update clipping, 200 epochs, seeds, final-epoch weights and no
validation split.

Output:
  trained_models/<tag>_forward_once[_s<seed>].pkl
  results/<tag>_training[_s<seed>].png   (local loss of every layer, test MSE of the truncated cascade)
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
from model import GRAD_CLIP, LR_FO, LR_OUT, FORCTRegressor
from perf_tracker import PerfRun, count_flops, peak_bytes

# the hyperparameters below are the ones of fo_basic (forward_once mode): change them there and here together
HIDDEN = (64, 32, 16)
EPOCHS = 200

MODELS_DIR = "trained_models"
OUT_DIR = "results"
PROJECT = "fo_rct"
MODE = "forward_once"


def train_one(X, y, dname: str, oname: str, cfg, seed: int = SEED) -> dict:
    X_tr, y_tr, X_te, y_te, _, _ = split_and_scale(X, y, seed, test=uji_test(dname, oname))
    n = len(X_tr)

    model = FORCTRegressor(
        in_size=X_tr.shape[1],
        hidden=cfg.hidden,
        seed=seed,
        lr_fo=cfg.lr_fo,
        lr_out=cfg.lr_out,
        grad_clip=cfg.grad_clip,
    )
    rng = np.random.default_rng(seed + 1)  # same sample order as fo_basic's forward_once

    arch = (
        f"{X_tr.shape[1]}->"
        + "->".join(str(h) for h in cfg.hidden)
        + "  (x skip into layers 2.., residual cascade, one linear head per layer, summed, "
        "online simultaneous local training)"
    )
    print(f"\n  [{dname}/{oname}]  {arch}  |  train={n} test={len(X_te)}")

    perf = PerfRun(PROJECT, dname, oname, MODE, arch, data=(X_tr, y_tr, X_te, y_te))
    t0 = time.time()

    step = lambda mdl, xb, yb: mdl.train_sample(xb, yb)  # noqa: E731
    perf.add(
        "train", count_flops(step, model, X_tr[0], y_tr[0]), n * cfg.epochs
    )  # all layers + heads
    peak = {"train_step": peak_bytes(step, model, X_tr[0], y_tr[0])}

    hist = model.train(
        X_tr, y_tr, cfg.epochs, rng, log_every=max(1, cfg.epochs // 4), on_epoch=perf.end_epoch
    )

    x1 = X_te[:1]
    infer = count_flops(lambda mdl, xb: mdl.predict(xb), model, x1)
    perf.add("eval", infer, len(X_te))
    peak["inference"] = peak_bytes(lambda mdl, xb: mdl.predict(xb), model, x1)

    train_mse = float(np.mean((model.predict(X_tr) - y_tr) ** 2))
    test_mse = float(np.mean((model.predict(X_te) - y_te) ** 2))
    cum = np.cumsum(model.layer_predictions(X_te), axis=0)  # the network truncated after each layer
    est = [float(np.mean((c - y_te) ** 2)) for c in cum]
    print(
        f"  -> sum of heads  train MSE={train_mse:.4f}  test MSE={test_mse:.4f}  ({time.time() - t0:.1f}s)"
    )
    print(
        "     test MSE of the cascade truncated after layer l: "
        + "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(est))
    )

    if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
        perf.finish(
            model,
            inference=infer,
            peak=peak,
            extra={
                "epochs_run": cfg.epochs,
                "n_updates": cfg.epochs * n,
                "update_steps": cfg.epochs * n,
                "batch_size": 1,
            },
        )

    return {
        "model": model,
        "arch": arch,
        "history": hist,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "layer_test_mse": est,
    }


def save_outputs(res: dict, tag: str, seed: int = SEED) -> None:
    sfx = seed_suffix(seed)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = res["model"]

    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}{sfx}.pkl"), "wb") as f:
        pickle.dump({"model": model, "arch": res["arch"]}, f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"FO-RCT (forward-once + skip connections + residual cascade) - {tag}",
        fontsize=13,
        fontweight="bold",
    )
    for level, hist in enumerate(res["history"]["layers"]):
        ax1.plot(range(1, len(hist) + 1), hist, lw=1.6, label=f"layer {level + 1}")
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch (all layers / heads trained simultaneously, online)")
    ax1.set_ylabel("Local MSE of (head - residual), running mean over the epoch")
    ax1.set_title("Per-layer local loss", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    levels = np.arange(1, len(res["layer_test_mse"]) + 1)
    ax2.bar(levels, res["layer_test_mse"], color="#3a86ff")
    ax2.set_xticks(levels)
    ax2.set_xticklabels([f"L1..{layer}" if layer > 1 else "L1" for layer in levels])
    ax2.set_ylabel("Test MSE (standardised target)")
    ax2.set_title(
        f"Cascade truncated after layer l   (final test MSE {res['test_mse']:.4f})", fontsize=10
    )
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_training{sfx}.png"), dpi=150)
    plt.close(fig)
    print(f"  -> saved: {MODELS_DIR}/{tag}_{MODE}{sfx}.pkl  and  {OUT_DIR}/{tag}_training{sfx}.png")


def main(cfg) -> None:
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None
    targets = {t.strip() for t in cfg.targets.split(",")} if cfg.targets else None

    print("=" * 66)
    print("  FO-RCT - Forward-Once + input skip connections + residual cascade targets")
    print(f"  hidden={cfg.hidden}  epochs={cfg.epochs} (online, 1 sample per update)")
    print(f"  lr_fo={cfg.lr_fo}  lr_out={cfg.lr_out}  grad_clip={cfg.grad_clip}")
    print("=" * 66)

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 66}\n  Dataset: {dname}\n{'=' * 66}")
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            if targets and oname not in targets:
                continue
            tag = f"{dname}_{oname.replace(' ', '_')}"
            for seed in seed_list(cfg.seeds):
                print(f"\n  --- {tag}, seed {seed} ({cfg.seeds} seed(s) in total) ---")
                res = train_one(X, y, dname, oname, cfg, seed)
                save_outputs(res, tag, seed)

    print(f"\n{'=' * 66}\n  Done. Models in {MODELS_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(
        prog="train",
        description="Online training of FO-RCT (Forward-Once + input skip "
        "connections + residual cascade targets).",
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated subset of dataset names (default: all)",
    )
    ap.add_argument(
        "--targets",
        type=str,
        default=None,
        help="comma-separated subset of output names, e.g. Longitude (default: all)",
    )
    ap.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="epochs of the simultaneous training of all layers and heads",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
        "its own split (default: 1 = only the base seed)",
    )
    ap.add_argument(
        "--lr-fo", dest="lr_fo", type=float, default=LR_FO, help="learning rate of the layers"
    )
    ap.add_argument(
        "--lr-out", dest="lr_out", type=float, default=LR_OUT, help="learning rate of the heads"
    )
    ap.add_argument("--grad-clip", dest="grad_clip", type=float, default=GRAD_CLIP)
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    return cfg


if __name__ == "__main__":
    main(parse_args())
