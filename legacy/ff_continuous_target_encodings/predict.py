"""
predict.py – Forward-Forward Fourier Regression: MAE/MSE evaluation
=====================================================================
Companion script to forward_forward_fourier_regression.py.

Loads a pre-trained checkpoint (model + encoder + scaler + target stats) and
evaluates it via the same grid-search inference rule used at training time:
    y_hat = argmax_{y_k} sum_l G_l(x, phi(y_k))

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

from legacy.ff_continuous_target_encodings.forward_forward_fourier_regression import (
    SEED, SPLIT, MODELS_DIR, DATASETS, GRID_K,
    build_model_and_encoder, predict_grid_search,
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
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_ff_fourier.pt")
    if not os.path.exists(model_path):
        print(f"  [WARNING] Model not found: {model_path}")
        return None
    checkpoint = torch.load(model_path, weights_only=False)
    print(f"  [LOADED] checkpoint from {model_path}")
    return checkpoint


def run_once(model, encoder, device, grid_k, X, y, run):
    """Evaluate a pre-trained model on a random test split, returning (MAE, RMSE)
    on the original target scale."""
    split_seed = SEED + run
    X_te, y_tes, ym, ys = _split_and_scale(X, y, split_seed)

    X_te_t = torch.from_numpy(X_te).float().to(device)
    y_grid = torch.linspace(float(y_tes.min()), float(y_tes.max()), grid_k, device=device)
    pred = predict_grid_search(model, encoder, X_te_t, y_grid).cpu().numpy()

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
            print(f"  [ff_fourier] {tag}: SKIPPED (model not found)")
            continue

        model, encoder, _ = build_model_and_encoder(checkpoint, device=device)
        grid_k = checkpoint.get("grid_k", args.grid_k)
        X, y = loader()

        list_mae, list_rmse = [], []
        for run in range(args.runs):
            mae, rmse = run_once(model, encoder, device, grid_k, X, y, run)
            print(f"  [ff_fourier] {tag} run {run}: MAE={mae:.4f}  RMSE={rmse:.4f}")
            list_mae.append(mae)
            list_rmse.append(rmse)

        df = pd.DataFrame({"MAE": list_mae, "RMSE": list_rmse})
        df.loc["mean"] = df.mean()

        metrics_path = os.path.join(OUT_DIR, f"{tag}_metrics_ff_fourier.csv")
        df.to_csv(metrics_path, index=True, index_label="index")
        print(f"  [ff_fourier] Metrics saved to {metrics_path} "
              f"(mean MAE={df.loc['mean', 'MAE']:.4f}, mean RMSE={df.loc['mean', 'RMSE']:.4f})")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="predict",
        description="Evaluate a pre-trained Forward-Forward Fourier regressor's MAE/RMSE over multiple runs.")
    ap.add_argument("--runs", type=int, default=N_RUNS,
                    help=f"number of repeated eval runs per dataset (default: {N_RUNS})")
    ap.add_argument("--grid_k", type=int, default=GRID_K,
                    help="number of grid-search candidates at inference (fallback if not in checkpoint)")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names to evaluate (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
