"""
predict.py - metrics for the trained FO-RCT (Forward-Once + skip connections + residual cascade)
===========================================================================================
Loads the checkpoints written by ``train.py`` (no retraining) and evaluates every seed's model
on the held-out test part of *its own* split: the dataset is split 80/20 with ``seed`` (UJIIndoorLoc:
the fixed validation file), features/targets are standardised on that split's training portion,
and MAE/RMSE are computed after de-normalising back to the original target scale.  Seed ``SEED``
is the base run (``<tag>_forward_once.pkl``); further seeds use ``..._s<seed>.pkl``.

UJIIndoorLoc errors are on the min-max scaled [0, 1] target scale (error / training range, as in
the FFR paper, Table 2), not in metres.

Output: ``results/<Dataset>_<Target>_metrics_forward_once.csv`` with one row per seed plus a
``mean`` and a ``std`` row (sample std over the seeds).

Usage:
    python3 predict.py
    python3 predict.py --seeds 5 --datasets Diabetes,Airfoil
"""

from __future__ import annotations

import argparse
import os
import pickle

import model as _model  # noqa: F401  - required so pickle can resolve the model class
import numpy as np
import pandas as pd
from data import DATASETS, iter_outputs, seed_list, seed_suffix, split_and_scale, uji_test

MODELS_DIR = "trained_models"
OUT_DIR = "results"
MODE = (
    "forward_once"  # model / metrics file-name suffix (matches train.py and compare_algorithms.py)
)
N_SEEDS = 5


def load_model(tag: str, seed: int):
    path = os.path.join(MODELS_DIR, f"{tag}_{MODE}{seed_suffix(seed)}.pkl")
    if not os.path.exists(path):
        print(f"  [WARNING] Model not found: {path}")
        return None
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    print(f"  [LOADED] {path}  ({bundle['arch']})")
    return bundle["model"]


def evaluate(net, X, y, seed: int, test=None):
    """(MAE, RMSE) on the original target scale; for UJIIndoorLoc (``test`` given) on the min-max scaled [0, 1]
    target scale instead (error / training range), not in metres."""
    _, _, X_te, y_te_std, ym, ys = split_and_scale(X, y, seed, test=test)
    pred = net.predict(X_te) * ys + ym
    true = y_te_std * ys + ym
    err = pred - true
    if test is not None:
        err = err / ys
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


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
                net = load_model(tag, seed)
                if net is None:
                    continue
                mae, rmse = evaluate(net, X, y, seed, test=uji_test(dname, oname))
                print(f"  [{MODE}] {tag} seed {seed}: MAE={mae:.4f}  RMSE={rmse:.4f}")
                rows.append((mae, rmse))
                seeds.append(seed)
            if not rows:
                print(f"  [{MODE}] {tag}: SKIPPED (no model found)")
                continue

            df = pd.DataFrame(rows, columns=["MAE", "RMSE"], index=seeds)
            df.loc["mean"] = df.iloc[: len(rows)].mean()
            df.loc["std"] = df.iloc[: len(rows)].std(ddof=1) if len(rows) > 1 else np.nan
            path = os.path.join(OUT_DIR, f"{tag}_metrics_{MODE}.csv")
            df.to_csv(path, index=True, index_label="index")
            print(
                f"  [{MODE}] Metrics saved to {path} "
                f"(n={len(rows)}, mean MAE={df.loc['mean', 'MAE']:.4f}, "
                f"mean RMSE={df.loc['mean', 'RMSE']:.4f})"
            )


def parse_args():
    ap = argparse.ArgumentParser(
        prog="predict", description="Evaluate the trained FO-RCT (MAE/RMSE)."
    )
    ap.add_argument(
        "--seeds",
        "--runs",
        dest="seeds",
        type=int,
        default=N_SEEDS,
        help=f"number of seeds to evaluate (SEED, SEED+1, ...; default: {N_SEEDS}); each "
        "model is evaluated on the test split of its own seed",
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated subset of dataset names (default: all)",
    )
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())
