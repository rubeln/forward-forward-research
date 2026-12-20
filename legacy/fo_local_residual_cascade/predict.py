"""
predict.py - metrics for the trained Local Residual Cascade models
==================================================================
Loads the checkpoints written by ``train.py`` (no retraining) and evaluates
them per seed: the model trained with seed ``s`` (``SEED, SEED+1, ...``; the
base seed keeps the legacy file name, others get ``_s<seed>``) is evaluated on
the test part of the 80/20 split drawn with that same seed.  Features/targets
are standardised on the split's training portion and MAE/RMSE are computed
after de-normalising back to the original target scale.

Output: ``results_comparison_forward/<Dataset>_<Target>_metrics_forward_forward.csv``
with one row per seed plus a ``mean`` and a ``std`` row - the same layout the comparison
scripts in this repository expect.

Usage:
    python3 predict.py
    python3 predict.py --runs 5 --datasets Diabetes,Airfoil
"""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd

from datasets import DATASETS, SEED, iter_outputs, seed_list, seed_suffix, split_and_scale, uji_test
import legacy.fo_local_residual_cascade.model as _model  # noqa: F401  - required so pickle can resolve the model class

OUT_DIR = "results_comparison_forward"
MODELS_DIR = "trained_models"
MODEL_MODE = "forward_once"  # Mode used when training/saving models
SAVE_MODE = "forward_forward"  # Mode to use when saving results for comparison
N_SEEDS = 5


def load_model(dname: str, oname: str, seed: int):
    path = os.path.join(MODELS_DIR, f"{dname}_{oname.replace(' ', '_')}_{MODEL_MODE}{seed_suffix(seed)}.pkl")
    if not os.path.exists(path):
        print(f"  [WARNING] Model not found: {path}")
        return None
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    print(f"  [LOADED] {path}  (best epoch {bundle['best_epoch']}, {bundle['arch']}, "
          f"active depth {bundle['active_depth']})")
    return bundle["model"]


def evaluate(net, X, y, seed: int, test=None):
    _, _, X_te, y_te_std, ym, ys = split_and_scale(X, y, seed, test=test)
    pred = net.predict(X_te) * ys + ym
    true = y_te_std * ys + ym
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def main(args) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    wanted = {d.strip() for d in args.datasets.split(",")} if args.datasets else None

    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        print(f"\n{'=' * 62}\n  Dataset: {dname}\n{'=' * 62}")
        X, Y = loader()

        for y, oname in iter_outputs(Y, onames):
            tag = f"{dname}_{oname.replace(' ', '_')}"
            rows, seeds = [], []
            for seed in seed_list(args.seeds):
                net = load_model(dname, oname, seed)
                if net is None:
                    continue
                mae, rmse = evaluate(net, X, y, seed, test=uji_test(dname, oname))
                print(f"  [forward_forward] {tag} seed {seed}: MAE={mae:.4f}  RMSE={rmse:.4f}")
                rows.append((mae, rmse))
                seeds.append(seed)
            if not rows:
                print(f"  [forward_forward] {tag}: SKIPPED (no model found)")
                continue

            df = pd.DataFrame(rows, columns=["MAE", "RMSE"], index=seeds)
            df.loc["mean"] = df.iloc[: len(rows)].mean()
            df.loc["std"] = df.iloc[: len(rows)].std(ddof=1) if len(rows) > 1 else np.nan
            path = os.path.join(OUT_DIR, f"{tag}_metrics_{SAVE_MODE}.csv")
            df.to_csv(path, index=True, index_label="index")
            print(f"  [forward_forward] Metrics saved to {path} "
                  f"(mean MAE={df.loc['mean', 'MAE']:.4f}, "
                  f"mean RMSE={df.loc['mean', 'RMSE']:.4f})")


def parse_args():
    ap = argparse.ArgumentParser(prog="predict",
                                 description="Evaluate trained LRC models (MAE/RMSE).")
    ap.add_argument("--seeds", "--runs", dest="seeds", type=int, default=N_SEEDS,
                    help=f"number of seeds to evaluate (SEED, SEED+1, ...; default: {N_SEEDS})")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())
