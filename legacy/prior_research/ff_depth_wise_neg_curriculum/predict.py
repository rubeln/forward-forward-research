"""
predict.py – Forward-Forward Depth-Wise Negative Curriculum metrics evaluation
================================================================================
Companion script for forward_once_regression_multiple.py in this directory. That
script trains the DepthWiseCurriculumFFRegressor once per dataset/output and only
plots the MSE curve over training epochs. This script instead repeats the same
train/test split recipe N_RUNS times per dataset/output combination, evaluates the
pre-trained (best-checkpoint) model via grid-search inference on the held-out test
split, computes MAE/MSE (denormalized back to the original target scale), and writes
a metrics_forward_forward.csv per dataset/output with one row per run plus a final
"mean" row -- mirroring fo_basic/predict.py's metrics_<mode>.csv style.

Usage:
    python3 predict.py
    python3 predict.py --runs 5
    python3 predict.py --datasets California_Housing
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from legacy.prior_research.ff_depth_wise_neg_curriculum.forward_depth_wise_curriculum import (
    SEED, MAX_EP, SPLIT, MODELS_DIR, GRID_K,
    DepthWiseCurriculumFFRegressor,
    load_california_housing, load_diabetes, load_energy_efficiency,
    load_superconductivity, load_concrete, load_airfoil, load_wine_quality,
    load_bike_sharing, load_auto_mpg
)

OUT_DIR = "results_comparison"
N_RUNS = 5
MODE = "forward_forward"

# All known datasets. _load_model() looks up trained_models/ for each entry and
# skips (with a warning) any dataset/output whose .pkl isn't present -- so this
# list does not need to be kept in sync with whichever DATASETS subset is
# currently active in forward_once_regression_multiple.py's main().
DATASETS = [("California_Housing", load_california_housing, ["MedHouseVal"])]
    # DATASETS = [
    #     ("California_Housing", load_california_housing, ["MedHouseVal"]),
    #     ("Diabetes",          load_diabetes,          ["Progress"]),
    #     ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    #     ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
    #     ("Concrete",          load_concrete,          ["Compressive_Strength"]),
    #     ("Airfoil",           load_airfoil,           ["Sound_Pressure"]),
    #     ("Wine_Quality",      load_wine_quality,      ["Quality"]),
    #     ("Bike_Sharing",      load_bike_sharing,      ["Count"]),
    #     ("Auto_MPG",          load_auto_mpg,          ["MPG"]),
    # ]


def _split_and_scale(X, y, seed):
    """Same 80/20 split + StandardScaler/target-standardization as run_experiment()
    in forward_once_regression_multiple.py, but with a run-specific seed."""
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


def _mae_rmse(pred, true):
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def _load_model(dname, oname):
    """Load a pre-trained model from disk, or None if not found."""
    safe_oname = oname.replace(" ", "_")
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_{MODE}.pkl")
    if not os.path.exists(model_path):
        print(f"  [WARNING] Model not found: {model_path}")
        return None
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print(f"  [LOADED] {MODE} model from {model_path}")
    return model


def run_once(model, X, y, run):
    """Evaluate a pre-trained model on a random test split via grid-search inference,
    returning (MAE, RMSE) on the original target scale."""
    if model is None:
        return None, None

    split_seed = SEED + run
    X_tr, y_trs, X_te, y_tes, ym, ys = _split_and_scale(X, y, split_seed)

    y_grid = np.linspace(float(y_trs.min()), float(y_trs.max()), GRID_K)
    pred = np.array([model.predict(x, y_grid) for x in X_te]) * ys + ym
    true = y_tes * ys + ym
    return _mae_rmse(pred, true)


def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)

    dataset_filter = None
    if args.datasets:
        dataset_filter = {name.strip() for name in args.datasets.split(",")}

    for dname, loader, onames in DATASETS:
        if dataset_filter and dname not in dataset_filter:
            continue

        print(f"\n{'=' * 62}\n  Dataset: {dname}\n{'=' * 62}")
        X, Y = loader()

        output_iter = (
            [(Y[:, oi], oname) for oi, oname in enumerate(onames)]
            if isinstance(Y, np.ndarray) and Y.ndim == 2
            else [(Y, onames[0])]
        )

        for y, oname in output_iter:
            tag = f"{dname}_{oname}"

            model = _load_model(dname, oname)
            if model is None:
                print(f"  [{MODE}] {tag}: SKIPPED (model not found)")
                continue

            list_mae, list_rmse = [], []
            for run in range(args.runs):
                mae, rmse = run_once(model, X, y, run)
                if mae is not None:
                    print(f"  [{MODE}] {tag} run {run}: MAE={mae:.4f}  RMSE={rmse:.4f}")
                    list_mae.append(mae)
                    list_rmse.append(rmse)

            if list_mae:
                df = pd.DataFrame({"MAE": list_mae, "RMSE": list_rmse})
                df.loc["mean"] = df.mean()

                metrics_path = os.path.join(OUT_DIR, f"{tag}_metrics_{MODE}.csv")
                df.to_csv(metrics_path, index=True, index_label="index")
                print(f"  [{MODE}] Metrics saved to {metrics_path} "
                      f"(mean MAE={df.loc['mean', 'MAE']:.4f}, mean RMSE={df.loc['mean', 'RMSE']:.4f})")
            else:
                print(f"  [{MODE}] {tag}: FAILED (no valid evaluations)")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="predict",
        description="Evaluate the Depth-Wise Negative Curriculum FF regressor's MAE+RMSE over multiple runs.")
    ap.add_argument("--runs", type=int, default=N_RUNS,
                    help=f"number of repeated train+eval runs per dataset/output (default: {N_RUNS})")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names to run (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
