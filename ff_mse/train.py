"""
train.py - greedy layer-wise training of the FF-MSE baseline
============================================================
Trains ``model.FFMSERegressor`` (the naive Forward-Forward regression baseline of the FFR paper,
see ``model.py`` for the algorithm) on every dataset/output.  Layer ``l`` is trained on its own
MSE ``(mean(h_l) - y)^2`` for a fixed number of epochs, frozen, and its normalised activity
(group-wise or batch normalisation, ``--norm``) becomes the input of layer ``l + 1``; nothing is
propagated backwards.  Finally the linear head is fitted on the frozen, concatenated group
goodness vectors.  All losses use the target rescaled to [0, 1] as in the paper; ``predict``
maps back to the standardised scale.  The final-epoch weights are used, so no validation split
is carved out of the training data.

Split, standardisation and UJIIndoorLoc handling come from ``data.py`` (identical to the other
projects).  No data-generation step is needed: datasets are loaded and split in-process.

Output:
  trained_models/<tag>_forward_forward[_s<seed>].pkl
  results/<tag>_training[_s<seed>].png   (local loss of every layer and of the head)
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
from model import NORMS, FFMSERegressor, default_groups
from perf_tracker import PerfRun, count_flops, peak_bytes

HIDDEN = (64, 32, 16)
EPOCHS = 100             # per layer, and for the head
BATCH = 32
LR = 3e-3

MODELS_DIR = "trained_models"
OUT_DIR = "results"
PROJECT = "ff_mse"
MODE = "forward_forward"


def train_one(X, y, dname: str, oname: str, cfg, seed: int = SEED) -> dict:
    X_tr, y_tr, X_te, y_te, _, _ = split_and_scale(X, y, seed, test=uji_test(dname, oname))
    n = len(X_tr)
    batch = min(cfg.batch, n)
    steps = n // batch * cfg.epochs                 # incomplete last batch of an epoch is dropped

    model = FFMSERegressor(in_size=X_tr.shape[1], hidden=cfg.hidden, groups=cfg.groups,
                           norm=cfg.norm, seed=seed)
    rng = np.random.default_rng(seed + 2)
    t_tr = model.set_target(y_tr)                   # every loss uses the target rescaled to [0, 1]

    arch = (f"{X_tr.shape[1]}->" + "->".join(str(h) for h in cfg.hidden)
            + f"  ({cfg.norm} norm, groups {'/'.join(str(k) for k in model.groups)} -> linear head)")
    print(f"\n  [{dname}/{oname}]  {arch}  |  train={n} test={len(X_te)}")

    perf = PerfRun(PROJECT, dname, oname, MODE, arch, progress_unit="layer",
                   data=(X_tr, y_tr, X_te, y_te))
    k = min(32, n)
    peak = {"train_step": 0}
    t0 = time.time()

    a, feats = model.normalize_input(X_tr), []
    perf.add("freeze", count_flops(model.normalize_input, X_tr[:k]) / k, n)
    for level in range(len(cfg.hidden)):
        step = lambda mdl, ab, tb: mdl.train_step(level, ab, tb, cfg.lr)  # noqa: E731
        perf.add("train", count_flops(step, model, a[:batch], t_tr[:batch]), steps)
        peak["train_step"] = max(peak["train_step"], peak_bytes(step, model, a[:batch], t_tr[:batch]))

        model.train_layer(level, a, t_tr, cfg.lr, cfg.epochs, cfg.batch, rng,
                          log_every=max(1, cfg.epochs // 4))

        # freeze: the normalised activity is the next layer's input, the goodness feeds the head
        def freeze(mdl, ab, level=level):
            h = mdl.activity(level, ab)
            mdl.freeze(level, h)
            return mdl.group_features(level, h), mdl.normalize(level, h)
        perf.add("freeze", count_flops(freeze, model, a[:k]) / k, n)
        h = model.activity(level, a)
        model.freeze(level, h)
        feats.append(model.group_features(level, h))
        a = model.normalize(level, h)
        perf.end_epoch(level + 1)
        print(f"  -> Layer {level + 1} frozen  local MSE (train)={model.history['layers'][level][-1]:.4f}")

    F = np.concatenate(feats, axis=1)
    head_step = lambda mdl, fb, tb: mdl.head_step(fb, tb, cfg.lr)  # noqa: E731
    perf.add("train", count_flops(head_step, model, F[:batch], t_tr[:batch]), steps)
    peak["train_step"] = max(peak["train_step"], peak_bytes(head_step, model, F[:batch], t_tr[:batch]))
    model.train_head(F, t_tr, cfg.lr, cfg.epochs, cfg.batch, rng, log_every=max(1, cfg.epochs // 4))
    perf.end_epoch(len(cfg.hidden) + 1)

    x1 = X_te[:1]
    infer = count_flops(lambda mdl, xb: mdl.predict(xb), model, x1)
    perf.add("eval", infer, len(X_te))
    peak["inference"] = peak_bytes(lambda mdl, xb: mdl.predict(xb), model, x1)

    train_mse = float(np.mean((model.predict(X_tr) - y_tr) ** 2))
    test_mse = float(np.mean((model.predict(X_te) - y_te) ** 2))
    est = [float(np.mean((e - y_te) ** 2)) for e in model.layer_estimates(X_te)]
    print(f"  -> head  train MSE={train_mse:.4f}  test MSE={test_mse:.4f}  ({time.time() - t0:.1f}s)")
    print("     test MSE of each layer's own estimate y_hat_l: " +
          "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(est)))

    if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
        perf.finish(model, inference=infer, peak=peak,
                    extra={"epochs_per_layer": cfg.epochs, "n_updates": steps * (len(cfg.hidden) + 1),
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
    fig.suptitle(f"FF-MSE baseline - {tag}", fontsize=13, fontweight="bold")
    for level, hist in enumerate(model.history["layers"]):
        ax1.plot(range(1, len(hist) + 1), hist, lw=1.6, label=f"layer {level + 1}  (K={model.groups[level]})")
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch (each layer trained in turn)")
    ax1.set_ylabel("Local MSE of (mean h - y), target in [0, 1]")
    ax1.set_title("Per-layer local loss", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, len(model.history["head"]) + 1), model.history["head"], lw=1.6, color="#06d6a0")
    ax2.set_yscale("log")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Head MSE, target in [0, 1]")
    ax2.set_title(f"Linear head on the group goodness   (test MSE {res['test_mse']:.4f})", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_training{sfx}.png"), dpi=150)
    plt.close(fig)
    print(f"  -> saved: {MODELS_DIR}/{tag}_{MODE}{sfx}.pkl  and  {OUT_DIR}/{tag}_training{sfx}.png")


def main(cfg) -> None:
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None
    groups = cfg.groups or default_groups(len(cfg.hidden))

    print("=" * 66)
    print("  FF-MSE baseline - naive Forward-Forward regression")
    print(f"  hidden={cfg.hidden}  groups={groups} (capped at width/2)  norm={cfg.norm}")
    print(f"  epochs/layer={cfg.epochs}  batch={cfg.batch}  lr={cfg.lr} (Adam, constant)")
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
                                 description="Greedy layer-wise training of the FF-MSE baseline.")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names (default: all)")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="epochs per layer and for the head")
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
