"""
predict.py – Forward-Once vs. Adam metrics evaluation
======================================================
Companion script to forward_once_regression_multiple_optimized_LR.py.

That script trains Forward-Once and Adam on each dataset once and only plots
the MSE curves over the training epochs. This script instead repeats the
same training recipe (same architecture, same per-dataset optimized
Forward-Once learning rates, same Adam hyperparameters) N_RUNS times per
dataset/output combination, computes MAE/MSE on the held-out test split
(denormalized back to the original target scale) for each run, and writes a
metrics_<mode>.csv per dataset/output/mode with one row per run plus a final
"mean" row -- mirroring ff_playground/src/predict.py's metrics_<mode>.csv
output style.

Usage:
    python3 predict.py
    python3 predict.py --runs 5 --epochs 200
    python3 predict.py --datasets Diabetes,Airfoil --modes forward_once
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from forward_once_regression_multiple_optimized_LR import (
    SEED, MAX_EP, SPLIT, LR_FO_DEF, LR_OUT_DEF, DATASET_LR,
    ForwardOnceRegressor, AdamRegressor,
    load_diabetes, load_energy_efficiency, load_superconductivity,
    load_concrete, load_airfoil, load_wine_quality, load_bike_sharing,
    load_auto_mpg,
)

OUT_DIR = "results_comparison_optimized_LR"
N_RUNS = 5
MODES = ["forward_once", "adam"]

DATASETS = [
    ("Diabetes", load_diabetes, ["Progress"]),
    ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
    ("Concrete", load_concrete, ["Compressive_Strength"]),
    ("Airfoil", load_airfoil, ["Sound_Pressure"]),
    ("Wine_Quality", load_wine_quality, ["Quality"]),
    ("Bike_Sharing", load_bike_sharing, ["Count"]),
    ("Auto_MPG", load_auto_mpg, ["MPG"]),
]


def _split_and_scale(X, y, seed):
    """Same 80/20 split + StandardScaler/target-standardization as run_experiment()
    in forward_once_regression_multiple_optimized_LR.py, but with a run-specific seed."""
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
    y_trs = (y_tr - ym) / ys
    y_tes = (y_te - ym) / ys
    return X_tr, y_trs, X_te, y_tes, ym, ys


def _mae_mse(pred, true):
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.mean(err ** 2))


def _train_forward_once(X_tr, y_trs, seed, epochs, lr_fo, lr_out):
    model = ForwardOnceRegressor(X_tr.shape[1])
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(X_tr)):
            model.train_sample(X_tr[i], y_trs[i], lr_fo=lr_fo, lr_out=lr_out)
    return model


def _train_adam(X_tr, y_trs, seed, epochs):
    model = AdamRegressor(X_tr.shape[1])
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(X_tr)):
            model.train_sample(X_tr[i], y_trs[i])
    return model


def run_once(mode, X, y, run, epochs, lr_fo, lr_out):
    """Train + evaluate a single run, returning (MAE, MSE) on the original target scale."""
    split_seed = SEED + run
    train_seed = split_seed + 1  # decorrelated from the split, mirrors SEED+1 in run_experiment()
    X_tr, y_trs, X_te, y_tes, ym, ys = _split_and_scale(X, y, split_seed)

    if mode == "forward_once":
        model = _train_forward_once(X_tr, y_trs, train_seed, epochs, lr_fo, lr_out)
    else:
        model = _train_adam(X_tr, y_trs, train_seed, epochs)

    pred = np.array([model.predict(x) for x in X_te]) * ys + ym
    true = y_tes * ys + ym
    return _mae_mse(pred, true)


def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)

    dataset_filter = None
    if args.datasets:
        dataset_filter = {name.strip() for name in args.datasets.split(",")}

    modes = [m.strip() for m in args.modes.split(",")]

    for dname, loader, onames in DATASETS:
        if dataset_filter and dname not in dataset_filter:
            continue

        lr_fo_opt, lr_out_opt = DATASET_LR.get(dname, (LR_FO_DEF, LR_OUT_DEF))
        print(f"\n{'=' * 62}\n  Dataset: {dname}\n{'=' * 62}")
        X, Y = loader()

        output_iter = (
            [(Y[:, oi], oname) for oi, oname in enumerate(onames)]
            if isinstance(Y, np.ndarray) and Y.ndim == 2
            else [(Y, onames[0])]
        )

        for y, oname in output_iter:
            tag = f"{dname}_{oname}"

            for mode in modes:
                list_mae, list_mse = [], []
                for run in range(args.runs):
                    mae, mse = run_once(mode, X, y, run, args.epochs, lr_fo_opt, lr_out_opt)
                    print(f"  [{mode}] {tag} run {run}: MAE={mae:.4f}  MSE={mse:.4f}")
                    list_mae.append(mae)
                    list_mse.append(mse)

                df = pd.DataFrame({"MAE": list_mae, "MSE": list_mse})
                df.loc["mean"] = df.mean()

                metrics_path = os.path.join(OUT_DIR, f"{tag}_metrics_{mode}.csv")
                df.to_csv(metrics_path, index=True, index_label="index")
                print(f"  [{mode}] Metrics saved to {metrics_path} "
                      f"(mean MAE={df.loc['mean', 'MAE']:.4f}, mean MSE={df.loc['mean', 'MSE']:.4f})")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="predict",
        description="Evaluate Forward-Once/Adam MAE+MSE over multiple runs per dataset.")
    ap.add_argument("--runs", type=int, default=N_RUNS,
                    help=f"number of repeated train+eval runs per dataset/mode (default: {N_RUNS})")
    ap.add_argument("--epochs", type=int, default=MAX_EP,
                    help=f"number of training epochs per run (default: {MAX_EP})")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names to run (default: all)")
    ap.add_argument("--modes", type=str, default=",".join(MODES),
                    help=f"comma-separated modes to run (default: {','.join(MODES)})")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
