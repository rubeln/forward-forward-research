"""
predict.py – Score-Matching / Density-Gradient FF Regression: MAE/MSE evaluation
==================================================================================
Companion script to score_matching_density_gradient.py.

Loads a pre-trained checkpoint (model + scaler + target stats) and evaluates it
via the same gradient-ascent inference rule used at training time: initialize y
at the training target mean (or a random value in range) and run T steps of
gradient ascent on the summed goodness sum_l G_l(x, y) w.r.t. y.

Mirrors regression_datasets/predict.py's evaluation convention: repeats the
same train/test split recipe --runs times with different seeds, computes
MAE/MSE on the held-out split (denormalized back to the original target
scale) for each run, and writes a metrics_<dataset>_<output>.csv with one row
per run plus a final "mean" row.

Usage:
    python3 predict.py
    python3 predict.py --dataset Diabetes --runs 5
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from legacy.ff_score_matching_n_density_gradient.score_matching_density_gradient import (
    SEED, SPLIT, MODELS_DIR, DATASETS, INFER_STEPS, INFER_LR, INFER_NOISE_SCALE, INFER_INIT,
    build_model, predict_gradient_ascent, init_y0,
)

OUT_DIR = "results"
N_RUNS = 10


def _split_and_scale(X, y, seed):
    """Same 80/20 split + StandardScaler/target-standardization used at training
    time, but with a run-specific seed (matches regression_datasets/predict.py)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * SPLIT)
    X_te, y_te = X[idx[:n_test]], y[idx[:n_test]]
    X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    ym = y_tr.mean()
    ys = y_tr.std() + 1e-8
    y_tes = (y_te - ym) / ys
    return X_te, y_tes, ym, ys


def _mae_rmse(pred, true):
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def _load_checkpoint(dname, oname):
    safe_oname = oname.replace(" ", "_")
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_score_matching.pt")
    if not os.path.exists(model_path):
        print(f"  [WARNING] Model not found: {model_path}")
        return None
    checkpoint = torch.load(model_path, weights_only=False)
    print(f"  [LOADED] checkpoint from {model_path}")
    return checkpoint


def run_once(model, device, checkpoint, X, y, run,
            infer_steps, infer_lr, infer_noise_scale, infer_init):
    """Evaluate a pre-trained model on a random test split, returning (MAE, RMSE)
    on the original target scale."""
    split_seed = SEED + run
    X_te, y_tes, ym, ys = _split_and_scale(X, y, split_seed)

    X_te_t = torch.from_numpy(X_te).float().to(device)
    rng = np.random.default_rng(split_seed)
    y0 = init_y0(X_te_t.shape[0], checkpoint["y_mean"], checkpoint["y_min"], checkpoint["y_max"],
                device, mode=infer_init, rng=rng)
    pred = predict_gradient_ascent(model, X_te_t, y_init=y0, steps=infer_steps,
                                   lr=infer_lr, noise_scale=infer_noise_scale).cpu().numpy()

    pred_orig = pred * ys + ym
    true_orig = y_tes * ys + ym
    return _mae_rmse(pred_orig, true_orig)


def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_filter = None
    if args.datasets:
        dataset_filter = {name.strip() for name in args.datasets.split(",")}

    for dname, (loader, oname) in DATASETS.items():
        if dataset_filter and dname not in dataset_filter:
            continue

        tag = f"{dname}_{oname}"
        print(f"\n{'=' * 62}\n  Dataset: {dname}\n{'=' * 62}")

        checkpoint = _load_checkpoint(dname, oname)
        if checkpoint is None:
            print(f"  [score_matching] {tag}: SKIPPED (model not found)")
            continue

        model, _ = build_model(checkpoint, device=device)
        infer_steps = args.infer_steps if args.infer_steps is not None else checkpoint.get("infer_steps", INFER_STEPS)
        infer_lr = args.infer_lr if args.infer_lr is not None else checkpoint.get("infer_lr", INFER_LR)
        infer_noise_scale = (args.infer_noise_scale if args.infer_noise_scale is not None
                             else checkpoint.get("infer_noise_scale", INFER_NOISE_SCALE))
        infer_init = args.infer_init or checkpoint.get("infer_init", INFER_INIT)
        X, y = loader()

        list_mae, list_rmse = [], []
        for run in range(args.runs):
            mae, rmse = run_once(model, device, checkpoint, X, y, run,
                                infer_steps, infer_lr, infer_noise_scale, infer_init)
            print(f"  [score_matching] {tag} run {run}: MAE={mae:.4f}  RMSE={rmse:.4f}")
            list_mae.append(mae)
            list_rmse.append(rmse)

        df = pd.DataFrame({"MAE": list_mae, "RMSE": list_rmse})
        df.loc["mean"] = df.mean()

        metrics_path = os.path.join(OUT_DIR, f"{tag}_metrics_score_matching.csv")
        df.to_csv(metrics_path, index=True, index_label="index")
        print(f"  [score_matching] Metrics saved to {metrics_path} "
              f"(mean MAE={df.loc['mean', 'MAE']:.4f}, mean RMSE={df.loc['mean', 'RMSE']:.4f})")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="predict",
        description="Evaluate a pre-trained Score-Matching / Density-Gradient FF regressor's "
                    "MAE/RMSE over multiple runs.")
    ap.add_argument("--runs", type=int, default=N_RUNS,
                    help=f"number of repeated eval runs per dataset (default: {N_RUNS})")
    ap.add_argument("--infer_steps", type=int, default=None,
                    help="override number of gradient-ascent steps at inference time (default: from checkpoint)")
    ap.add_argument("--infer_lr", type=float, default=None,
                    help="override gradient-ascent step size (default: from checkpoint)")
    ap.add_argument("--infer_noise_scale", type=float, default=None,
                    help="override Langevin noise multiplier (default: from checkpoint)")
    ap.add_argument("--infer_init", type=str, default=None, choices=["mean", "random"],
                    help="override y^(0) initialization strategy (default: from checkpoint)")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names to evaluate (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
