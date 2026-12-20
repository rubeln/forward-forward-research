"""
3_predict.py – Distance-Aware Negative Sampling: prediction & metrics evaluation
===================================================================================
Companion script #3 (of 3), mirroring fo_basic/predict.py's output style.
Loads each dataset's pre-trained models/<dataset>_<output>_ff_distance_aware.npz
(written by 2_train_ff_regression.py), re-splits/re-standardizes the source dataset
--runs times (same 80/20 recipe as 1_generate_ff_data.py's generate_ff_dataset(),
one fresh seed per run -- the same convention fo_basic/predict.py uses
to evaluate its own fixed, pre-trained checkpoints against multiple held-out
splits), and writes per dataset/output:

  results/<tag>_predictions_forward_forward.csv  -- real, predicted, error, run
                                                     (actual per-sample predictions)
  results/<tag>_metrics_forward_forward.csv      -- MAE, MSE per run + a "mean" row

Usage:
    python3 3_predict.py
    python3 3_predict.py --runs 5
    python3 3_predict.py --datasets California_Housing,Diabetes
"""

import argparse
import importlib.util
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_sibling_module(filename, modname):
    """Numeric-prefixed filenames (1_generate_ff_data.py, 2_train_ff_regression.py)
    aren't valid `import` identifiers, so load them from their file path instead."""
    spec = importlib.util.spec_from_file_location(modname, os.path.join(_THIS_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_gen   = _load_sibling_module("1_generate_ff_data.py", "_ff_gen")
_train = _load_sibling_module("2_train_ff_regression.py", "_ff_train")

SEED, SPLIT = _gen.SEED, _gen.SPLIT
seed_list, seed_suffix = _gen.seed_list, _gen.seed_suffix
DistanceAwareFFRegressor = _train.DistanceAwareFFRegressor
MODELS_DIR = _train.MODELS_DIR

OUT_DIR = "results"
N_SEEDS = 5
MODE    = "forward_forward"

DATASETS = [
    ("California_Housing", _gen.load_california_housing, ["MedHouseVal"]),
    ("Diabetes",          _gen.load_diabetes,          ["Progress"]),
    ("Energy_Efficiency", _gen.load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    ("Superconductivity", _gen.load_superconductivity, ["Critical_Temp"]),
    ("Concrete",          _gen.load_concrete,          ["Compressive_Strength"]),
    ("Airfoil",           _gen.load_airfoil,           ["Sound_Pressure"]),
    ("Wine_Quality",      _gen.load_wine_quality,      ["Quality"]),
    ("Bike_Sharing",      _gen.load_bike_sharing,      ["Count"]),
    ("Auto_MPG",          _gen.load_auto_mpg,          ["MPG"]),
    ("Appliances_Energy", _gen.load_appliances_energy, ["Appliances"]),
    ("Machine_Tool_Wear", _gen.load_machine_tool_wear, ["Vb"]),
    ("UJIIndoorLoc",      _gen.load_uji_indoor_loc,    ["Longitude", "Latitude"]),
]


def _split_and_scale(X, y, seed, test=None):
    """Same 80/20 split + StandardScaler/target-standardization as
    1_generate_ff_data.py's generate_ff_dataset(), but with a run-specific seed
    (only the held-out test half is needed here, the model is already trained).
    With ``test=(X_te, y_te)`` (UJIIndoorLoc) the given test set is used and the target is min-max scaled to
    [0, 1] on the training data instead."""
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
    sc.fit(X_tr)
    X_te = sc.transform(X_te)
    if test is None:
        ym = y_tr.mean()
        ys = y_tr.std() + 1e-8
    else:
        ym = y_tr.min()
        ys = y_tr.max() - y_tr.min() + 1e-8
    y_tes = (y_te - ym) / ys
    return X_te, y_tes, ym, ys


def _load_model(dname, oname, seed):
    """Reconstruct a DistanceAwareFFRegressor from its saved .npz, or None if not found."""
    safe_oname = oname.replace(" ", "_")
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_ff_distance_aware{seed_suffix(seed)}.npz")
    if not os.path.exists(model_path):
        print(f"  [WARNING] Model not found: {model_path}")
        return None

    payload = np.load(model_path)
    n_layers = sum(1 for k in payload.files if k.startswith("W_"))
    model = DistanceAwareFFRegressor(
        int(payload["in_size"]), hidden=list(payload["hidden"]), theta=float(payload["theta"]))
    model.W = [payload[f"W_{l}"] for l in range(n_layers)]
    model.w_readout_list = [payload[f"w_readout_{l}"] for l in range(n_layers)]
    print(f"  [LOADED] {MODE} model from {model_path}")
    return model


def run_once(model, X, y, seed, test=None):
    """Evaluate the model trained with `seed` on the test split of that same seed,
    returning (mae, rmse, pred, true). pred / true are on the original target scale, mae / rmse too, except
    for UJIIndoorLoc (``test`` given), where mae / rmse are on the min-max scaled [0, 1] target scale (error divided
    by the training range, as in the FFR paper, arXiv:2606.03927 Table 2) instead of in metres."""
    if model is None:
        return None, None, None, None

    X_te, y_tes, ym, ys = _split_and_scale(X, y, seed, test=test)
    pred = model.predict(X_te) * ys + ym
    true = y_tes * ys + ym
    err = pred - true
    if test is not None:
        err = err / ys
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return mae, rmse, pred, true


def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)

    dataset_filter = {n.strip() for n in args.datasets.split(",")} if args.datasets else None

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

            list_mae, list_rmse, all_predictions, seeds = [], [], [], []
            for seed in seed_list(args.seeds):
                model = _load_model(dname, oname, seed)
                if model is None:
                    continue
                mae, rmse, pred, true = run_once(model, X, y, seed, test=_gen.uji_test(dname, oname))
                if mae is not None:
                    print(f"  [{MODE}] {tag} seed {seed}: MAE={mae:.4f}  RMSE={rmse:.4f}")
                    list_mae.append(mae)
                    list_rmse.append(rmse)
                    seeds.append(seed)
                    all_predictions.append(pd.DataFrame({
                        "real": true, "predicted": pred, "error": np.abs(true - pred), "run": seed,
                    }))

            if list_mae:
                predictions_path = os.path.join(OUT_DIR, f"{tag}_predictions_{MODE}.csv")
                pd.concat(all_predictions, ignore_index=True).to_csv(
                    predictions_path, index=True, index_label="index")
                print(f"  [{MODE}] Predictions saved to {predictions_path}")

                df = pd.DataFrame({"MAE": list_mae, "RMSE": list_rmse}, index=seeds)
                df.loc["mean"] = df.iloc[: len(seeds)].mean()
                df.loc["std"] = df.iloc[: len(seeds)].std(ddof=1) if len(seeds) > 1 else np.nan
                metrics_path = os.path.join(OUT_DIR, f"{tag}_metrics_{MODE}.csv")
                df.to_csv(metrics_path, index=True, index_label="index")
                print(f"  [{MODE}] Metrics saved to {metrics_path} "
                      f"(mean MAE={df.loc['mean', 'MAE']:.4f}, mean RMSE={df.loc['mean', 'RMSE']:.4f})")
            else:
                print(f"  [{MODE}] {tag}: FAILED (no valid evaluations)")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="3_predict",
        description="Evaluate the Distance-Aware Negative Sampling FF regressor's MAE/RMSE "
                    "and dump actual per-sample predictions over multiple runs.")
    ap.add_argument("--seeds", "--runs", dest="seeds", type=int, default=N_SEEDS,
                    help=f"number of seeds to evaluate (SEED, SEED+1, ...; default: {N_SEEDS}); each "
                         "model is evaluated on the test split of its own seed")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names to run (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
