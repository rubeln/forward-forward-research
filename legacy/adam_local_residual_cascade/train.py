"""
train.py - fit the Adam Residual Cascade on the regression benchmarks
=====================================================================
Backprop control for ``../fo_local_residual_cascade``: identical architecture,
objective, schedules and regularisation, but the gradient is propagated
through the whole network (see model.py).  Trains one model per
dataset/target, keeps the checkpoint with the lowest *validation* MSE (the
validation split is carved out of the training portion, so the test split
stays untouched during model selection) and writes it to
``trained_models/<Dataset>_<Target>_adam.pkl``.

Metrics are only *evaluated* here; use ``predict.py`` to produce the
comparable ``*_metrics_adam.csv`` files without retraining.

Usage:
    python3 train.py
    python3 train.py --datasets Diabetes,Airfoil --epochs 150
    python3 train.py --lr 3e-3 --batch 32 --hidden 64,32,16
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from datasets import DATASETS, SEED, iter_outputs, seed_list, seed_suffix, split_and_scale, uji_test
from legacy.adam_local_residual_cascade.model import AdamResidualCascade
from legacy.adam_local_residual_cascade.perf_tracker import PerfRun, count_flops, peak_bytes

HIDDEN = (64, 32, 16)
EPOCHS = 200
BATCH = 32
LR = 3e-3
LR_FLOOR = 0.05          # cosine decay target, as a fraction of LR
VAL_FRACTION = 0.125     # of the training portion -> 10 % of the full dataset
PATIENCE = 60
LEAK = 0.1
SHRINK = 1.0
LAMBDA_VAR = 0.1
LAMBDA_COV = 0.01
REG_CAP = 0.3            # anti-collapse gradient <= REG_CAP x task gradient
WEIGHT_DECAY = 10.0      # per epoch, not per update

OUT_DIR = "results_comparison_adam"
MODELS_DIR = "trained_models"
PROJECT = "adam_local_residual_cascade"
MODE = "adam"            # file-name suffix, kept for cross-project comparability


def _mse(model, X, y) -> float:
    return float(np.mean((model.predict(X) - y) ** 2))


def train_one(X, y, dname: str, oname: str, cfg, seed: int = SEED) -> dict:
    X_tr, y_tr, X_te, y_te, ym, ys = split_and_scale(X, y, seed, test=uji_test(dname, oname))

    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(X_tr))
    n_val = max(1, int(len(X_tr) * VAL_FRACTION))
    X_val, y_val = X_tr[order[:n_val]], y_tr[order[:n_val]]
    X_fit, y_fit = X_tr[order[n_val:]], y_tr[order[n_val:]]

    model = AdamResidualCascade(
        in_size=X_fit.shape[1], hidden=cfg.hidden, leak=cfg.leak, shrink=cfg.shrink,
        lambda_var=cfg.lambda_var, lambda_cov=cfg.lambda_cov, reg_cap=cfg.reg_cap,
        weight_decay=cfg.weight_decay, seed=seed)
    model.set_steps_per_epoch(int(np.ceil(len(X_fit) / cfg.batch)))

    arch = f"{X_fit.shape[1]}->" + "->".join(str(h) for h in cfg.hidden)
    print(f"\n  [{dname}/{oname}]  {arch}  |  fit={len(X_fit)} val={len(X_val)} test={len(X_te)}")

    hist = {"train": [], "val": [], "test": []}
    best = {"val": float("inf"), "epoch": 0, "state": copy.deepcopy(model)}
    t0 = time.time()

    # FLOPs are measured on one representative unit and multiplied by how often it ran
    perf = PerfRun(PROJECT, dname, oname, MODE, arch,
                   data=(X_fit, y_fit, X_val, y_val, X_te, y_te))
    step_cost, row_cost = {}, {}
    peak = {}
    k = min(32, len(X_val))
    n_updates = 0

    def train_step_cost(idx, lr):
        if len(idx) not in step_cost:
            args = (model, X_fit[idx], y_fit[idx], lr)
            step = lambda m, xb, yb, s: m.train_batch(xb, yb, s)  # noqa: E731
            step_cost[len(idx)] = count_flops(step, *args)
            if "train_step" not in peak:
                peak["train_step"] = peak_bytes(step, *args)
        return step_cost[len(idx)]

    def eval_row_cost(kind):
        key = (kind, model.active_depth if kind == "predict" else None)
        if key not in row_cost:
            fn = (lambda m, xb, yb: _mse(m, xb, yb)) if kind == "predict" else \
                 (lambda m, xb, yb: m.select_depth(xb, yb))
            row_cost[key] = count_flops(fn, model, X_val[:k], y_val[:k]) / k
        return row_cost[key]

    for ep in range(1, cfg.epochs + 1):
        lr = cfg.lr * (LR_FLOOR + (1.0 - LR_FLOOR) *
                       0.5 * (1.0 + np.cos(np.pi * (ep - 1) / cfg.epochs)))
        perm = rng.permutation(len(X_fit))
        for start in range(0, len(perm), cfg.batch):
            idx = perm[start:start + cfg.batch]
            if len(idx) < 2:
                continue
            perf.add("train", train_step_cost(idx, lr))
            n_updates += 1
            model.train_batch(X_fit[idx], y_fit[idx], lr)

        # how many cascade terms to trust is itself selected on the validation split
        depth = model.select_depth(X_val, y_val)
        hist["train"].append(_mse(model, X_fit, y_fit))
        hist["val"].append(_mse(model, X_val, y_val))
        hist["test"].append(_mse(model, X_te, y_te))
        perf.add("eval", eval_row_cost("depth"), len(X_val))
        perf.add("eval", eval_row_cost("predict"), len(X_fit) + len(X_val) + len(X_te))
        perf.end_epoch(ep)

        if hist["val"][-1] < best["val"] - 1e-6:
            best = {"val": hist["val"][-1], "epoch": ep, "state": copy.deepcopy(model)}
        if ep == 1 or ep % 25 == 0 or ep == cfg.epochs:
            print(f"    ep {ep:>3d}/{cfg.epochs}  lr={lr:.2e}  depth={depth}  "
                  f"train={hist['train'][-1]:.4f}  val={hist['val'][-1]:.4f}  "
                  f"test={hist['test'][-1]:.4f}")
        if ep - best["epoch"] >= cfg.patience:
            print(f"    early stop at epoch {ep} (no val improvement for {cfg.patience} epochs)")
            break

    best_model = best["state"]
    profile = best_model.depth_profile(X_te, y_te)
    perf.add("eval", eval_row_cost("depth"), len(X_te) + len(X_val))
    x1 = X_te[:1]
    infer = count_flops(lambda m, xb: m.predict(xb), best_model, x1)
    perf.add("eval", infer, len(X_te))
    print(f"  -> best epoch {best['epoch']}  depth={best_model.active_depth}  "
          f"val MSE={best['val']:.4f}  test MSE={_mse(best_model, X_te, y_te):.4f}  "
          f"({time.time() - t0:.1f}s)")
    print("     cumulative test MSE after layer: " +
          "  ".join(f"L{i + 1}={v:.4f}" for i, v in enumerate(profile)))

    peak["inference"] = peak_bytes(lambda m, xb: m.predict(xb), best_model, x1)
    if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
        perf.finish(best_model, inference=infer, peak=peak,
                    extra={"epochs_run": len(hist["train"]), "best_epoch": best["epoch"],
                           "active_depth": best_model.active_depth,
                           "n_updates": n_updates, "batch_size": cfg.batch})

    return {"model": best_model, "hist": hist, "profile": profile,
            "best_epoch": best["epoch"], "arch": arch,
            "active_depth": best_model.active_depth,
            "y_mean": ym, "y_std": ys}


def save_outputs(res: dict, dname: str, oname: str, seed: int = SEED) -> None:
    sfx = seed_suffix(seed)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{dname}_{oname.replace(' ', '_')}"

    with open(os.path.join(MODELS_DIR, f"{tag}_{MODE}{sfx}.pkl"), "wb") as f:
        pickle.dump({"model": res["model"], "best_epoch": res["best_epoch"],
                     "arch": res["arch"], "active_depth": res["active_depth"],
                     "y_mean": res["y_mean"], "y_std": res["y_std"]}, f)

    hist, profile = res["hist"], res["profile"]
    eps = range(1, len(hist["train"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Adam Residual Cascade - {dname} ({oname})", fontsize=13, fontweight="bold")

    ax1.plot(eps, hist["train"], color="#3a86ff", lw=1.6, label="Train")
    ax1.plot(eps, hist["val"], color="#8338ec", lw=1.6, ls="--", label="Validation")
    ax1.plot(eps, hist["test"], color="#ff6b6b", lw=1.6, ls=":", label="Test")
    ax1.axvline(res["best_epoch"], color="gray", lw=1.0, alpha=0.7)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE (standardized targets)")
    ax1.set_title(f"Architecture: {res['arch']}  |  best epoch {res['best_epoch']}", fontsize=10)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    depth = np.arange(1, len(profile) + 1)
    ax2.plot(depth, profile, "o-", color="#06d6a0", lw=1.8)
    ax2.axvline(res["active_depth"], color="gray", lw=1.0, alpha=0.7)
    ax2.set_xticks(depth)
    ax2.set_xlabel("Cascade truncated after layer")
    ax2.set_ylabel("Test MSE")
    ax2.set_title(f"Do the deep layers still contribute?  (active depth: {res['active_depth']})",
                  fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{tag}_mse{sfx}.png"), dpi=150)
    plt.close(fig)
    print(f"  -> saved: {MODELS_DIR}/{tag}_{MODE}{sfx}.pkl  and  {OUT_DIR}/{tag}_mse{sfx}.png")


def main(cfg) -> None:
    wanted = {d.strip() for d in cfg.datasets.split(",")} if cfg.datasets else None

    print("=" * 66)
    print("  Adam Residual Cascade - backprop regression benchmark")
    print(f"  hidden={cfg.hidden}  epochs={cfg.epochs}  batch={cfg.batch}  lr={cfg.lr}")
    print(f"  shrink={cfg.shrink}  lambda_var={cfg.lambda_var}  lambda_cov={cfg.lambda_cov}"
          f"  reg_cap={cfg.reg_cap}  weight_decay={cfg.weight_decay}/epoch")
    print("=" * 66)

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 66}\n  Dataset: {dname}\n{'=' * 66}")
        X, Y = loader()
        for y, oname in iter_outputs(Y, onames):
            for seed in seed_list(cfg.seeds):
                print(f"\n  --- seed {seed} ({cfg.seeds} seed(s) in total) ---")
                res = train_one(X, y, dname, oname, cfg, seed)
                save_outputs(res, dname, oname, seed)

    print(f"\n{'=' * 66}\n  Done. Models in {MODELS_DIR}/, plots in {OUT_DIR}/\n{'=' * 66}")


def parse_args():
    ap = argparse.ArgumentParser(prog="train", description=__doc__.split("\n")[1])
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names (default: all)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
                         "its own split (default: 1 = only the base seed)")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--leak", type=float, default=LEAK)
    ap.add_argument("--shrink", type=float, default=SHRINK,
                    help="boosting-style damping of each layer's contribution (l > 0)")
    ap.add_argument("--lambda-var", type=float, default=LAMBDA_VAR,
                    help="weight of the variance hinge (anti-collapse)")
    ap.add_argument("--lambda-cov", type=float, default=LAMBDA_COV,
                    help="weight of the covariance penalty (anti-collapse)")
    ap.add_argument("--reg-cap", type=float, default=REG_CAP,
                    help="cap of the anti-collapse gradient relative to the task gradient")
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY,
                    help="decoupled weight decay per epoch on W and the head weights")
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN))
    cfg = ap.parse_args()
    cfg.hidden = tuple(int(h) for h in cfg.hidden.split(","))
    return cfg


if __name__ == "__main__":
    main(parse_args())
