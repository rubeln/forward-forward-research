"""
predict.py – Forward-Once vs. Adam metrics evaluation
======================================================
Companion script for the model-training scripts in this directory
(forward_once_regression_multiple.py and forward_once_regression_multiple_optimized_LR.py).
Both save their final-epoch checkpoints to trained_models/<dataset>_<output>_<mode>.pkl
(mode in "forward_once"/"adam_mb32"), so this script only needs symbols that are identical in both
modules (ForwardOnceRegressor/AdamRegressor/loaders). Checkpoints saved while the trainer ran as
``__main__`` record their classes as ``__main__.*``; _TrainerUnpickler maps those back to the
trainer module.

Those scripts train Forward-Once (and, for forward_once_regression_multiple.py, also Adam) on
each dataset once and only plot the MSE curves over the training epochs. This script instead
repeats the same train/test split recipe N_RUNS times per dataset/output combination, computes
MAE/RMSE on the held-out test split (denormalized back to the original target scale) for each
run, and writes a metrics_<mode>.csv per dataset/output/mode with one row per run plus a final
"mean" row -- mirroring ff_playground/src/predict.py's metrics_<mode>.csv output style.

Usage:
    python3 predict.py
    python3 predict.py --seeds 5
    python3 predict.py --datasets Diabetes,Airfoil --modes forward_once,adam_mb32
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from forward_once_regression_multiple import (
    MAX_EP,
    MODELS_DIR,
    SPLIT,
    load_airfoil,
    load_appliances_energy,
    load_auto_mpg,
    load_bike_sharing,
    load_california_housing,
    load_concrete,
    load_diabetes,
    load_energy_efficiency,
    load_machine_tool_wear,
    load_superconductivity,
    load_uji_indoor_loc,
    load_wine_quality,
    seed_list,
    seed_suffix,
    uji_test,
)
from sklearn.preprocessing import StandardScaler

OUT_DIR = "results_comparison_forward"
OUT_DIR_BY_MODE = {"adam_mb32": "results_comparison_adam_mb32"}  # modes not listed use OUT_DIR
N_SEEDS = 5
MODES = ["forward_once", "adam_mb32"]  # must match VALID_MODES in forward_once_regression_multiple.py

# All known datasets. _load_model() looks up trained_models/ for each entry and
# skips (with a warning) any dataset/output whose .pkl isn't present -- so this
# list does not need to be kept in sync with whichever DATASETS subset is
# currently active in forward_once_regression_multiple_optimized_LR.py's main().
# This also means predict.py always reflects whatever was most recently trained,
# instead of silently re-evaluating an old, stale model for a dataset that
# hasn't been retrained in a while.
DATASETS = [
    ("California_Housing", load_california_housing, ["MedHouseVal"]),
    ("Diabetes", load_diabetes, ["Progress"]),
    ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
    ("Concrete", load_concrete, ["Compressive_Strength"]),
    ("Airfoil", load_airfoil, ["Sound_Pressure"]),
    ("Wine_Quality", load_wine_quality, ["Quality"]),
    ("Bike_Sharing", load_bike_sharing, ["Count"]),
    ("Auto_MPG", load_auto_mpg, ["MPG"]),
    ("Appliances_Energy", load_appliances_energy, ["Appliances"]),
    ("Machine_Tool_Wear", load_machine_tool_wear, ["Vb"]),
    ("UJIIndoorLoc", load_uji_indoor_loc, ["Longitude", "Latitude"]),
]


def _split_and_scale(X, y, seed, test=None):
    """Same 80/20 split + StandardScaler/target-standardization as run_experiment()
    in forward_once_regression_multiple.py, but with a run-specific seed. With ``test=(X_te, y_te)``
    (UJIIndoorLoc) the given test set is used and the target is min-max scaled to [0, 1] on the training data."""
    if test is None:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X))
        n_test = int(len(X) * SPLIT)
        X_te, y_te = X[idx[:n_test]], y[idx[:n_test]]
        X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]
    else:
        X_tr, y_tr = X, y
        X_te, y_te = test

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    if test is None:
        ym = y_tr.mean()
        ys = y_tr.std() + 1e-8
    else:
        ym = y_tr.min()
        ys = y_tr.max() - y_tr.min() + 1e-8
    y_trs = (y_tr - ym) / ys
    y_tes = (y_te - ym) / ys
    return X_tr, y_trs, X_te, y_tes, ym, ys


def _mae_rmse(pred, true):
    err = pred - true
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))


class _TrainerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__":
            module = "forward_once_regression_multiple"
        return super().find_class(module, name)


def _load_model(dname, oname, mode, seed):
    """Load a pre-trained model from disk.

    Args:
        dname: dataset name (e.g., "California_Housing")
        oname: output name (e.g., "MedHouseVal")
        mode: "forward_once" or "adam_mb32"

    Returns:
        Loaded model object, or None if not found
    """
    safe_oname = oname.replace(" ", "_")
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_{mode}{seed_suffix(seed)}.pkl")
    if not os.path.exists(model_path):
        print(f"  [WARNING] Model not found: {model_path}")
        return None
    with open(model_path, "rb") as f:
        model = _TrainerUnpickler(f).load()
    print(f"  [LOADED] {mode} model from {model_path}")
    return model


def run_once(mode, model, X, y, seed, test=None):
    """Evaluate a pre-trained model on a random test split, returning (MAE, RMSE) on the original target scale.
    For UJIIndoorLoc (``test`` given) they are on the min-max scaled [0, 1] target scale instead (error divided by
    the training range, as in the FFR paper, arXiv:2606.03927 Table 2), not in metres.

    Args:
        mode: "forward_once" or "adam_mb32"
        model: pre-trained model object (or None to skip)
        X: input features
        y: target values
        seed: seed the model was trained with (its own 80/20 test split is used)

    Returns:
        (mae, rmse) tuple on the original target scale, or (None, None) if model is None
    """
    if model is None:
        return None, None

    split_seed = seed
    X_tr, y_trs, X_te, y_tes, ym, ys = _split_and_scale(X, y, split_seed, test=test)

    pred = np.array([model.predict(x) for x in X_te]) * ys + ym
    true = y_tes * ys + ym
    if test is not None:
        return _mae_rmse(pred / ys, true / ys)
    return _mae_rmse(pred, true)


def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)

    dataset_filter = None
    if args.datasets:
        dataset_filter = {name.strip() for name in args.datasets.split(",")}

    modes = [m.strip() for m in args.modes.split(",")]
    unknown = set(modes) - set(MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {MODES}")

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

            for mode in modes:
                # Load the pre-trained model
                list_mae, list_rmse, seeds = [], [], []
                for seed in seed_list(args.seeds):
                    model = _load_model(dname, oname, mode, seed)
                    if model is None:
                        continue
                    mae, rmse = run_once(mode, model, X, y, seed, test=uji_test(dname, oname))
                    if mae is not None:
                        print(f"  [{mode}] {tag} seed {seed}: MAE={mae:.4f}  RMSE={rmse:.4f}")
                        list_mae.append(mae)
                        list_rmse.append(rmse)
                        seeds.append(seed)

                if list_mae:
                    df = pd.DataFrame({"MAE": list_mae, "RMSE": list_rmse}, index=seeds)
                    df.loc["mean"] = df.iloc[: len(seeds)].mean()
                    df.loc["std"] = df.iloc[: len(seeds)].std(ddof=1) if len(seeds) > 1 else np.nan

                    out_dir = OUT_DIR_BY_MODE.get(mode, OUT_DIR)
                    os.makedirs(out_dir, exist_ok=True)
                    metrics_path = os.path.join(out_dir, f"{tag}_metrics_{mode}.csv")
                    df.to_csv(metrics_path, index=True, index_label="index")
                    print(
                        f"  [{mode}] Metrics saved to {metrics_path} "
                        f"(mean MAE={df.loc['mean', 'MAE']:.4f}, mean RMSE={df.loc['mean', 'RMSE']:.4f})"
                    )
                else:
                    print(f"  [{mode}] {tag}: FAILED (no valid evaluations)")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="predict",
        description="Evaluate Forward-Once/Adam MAE+RMSE over multiple runs per dataset.",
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
        "--epochs",
        type=int,
        default=MAX_EP,
        help=f"number of training epochs per run (default: {MAX_EP})",
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="comma-separated subset of dataset names to run (default: all)",
    )
    ap.add_argument(
        "--modes",
        type=str,
        default=",".join(MODES),
        help=f"comma-separated modes to run (default: {','.join(MODES)})",
    )
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
