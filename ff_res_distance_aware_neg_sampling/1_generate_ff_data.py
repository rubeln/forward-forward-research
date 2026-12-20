"""
1_generate_ff_data.py – Distance-Aware Negative Sampling: Dataset Generation
=============================================================================
Companion script #1 (of 2) for the Forward-Forward regressor described in
../.prompts/distance_aware_negative_sampling.md. Loads each dataset using the
exact same loaders/imports/scaling recipe as
fo_basic/forward_once_regression_multiple.py, then builds static
Positive/Negative splits for layer-wise Forward-Forward goodness training:

  Positive:  (x_i, y_i)                          -- the true sample
  Negative:  (x_i, y_i + Delta), (x_i, y_i - Delta)
             Delta = delta_factor * std(y_train)  (per dataset/output, computed
             on the standardized training targets -- see generate_ff_dataset()).
             delta_factor defaults to an adaptive, per-dataset/output value
             derived from the coefficient of variation (1 / (1 + CV), clamped
             to [CV_FACTOR_MIN, CV_FACTOR_MAX]); pass --delta_factor to use a
             fixed value for all datasets instead.

Both X and y are standardized (StandardScaler / mean-std) exactly like the
Forward-Once script, so the network never sees raw units; run 2_train_ff_regression.py
next, which loads the .npz files written here. Each dataset/output combination
gets its own data/<dataset>_<output>_ff.npz containing X_train, y_train_pos,
y_train_neg, X_test, y_test (plus y_mean/y_std/delta so
2_train_ff_regression.py can report MSE/R^2 on the original target scale).

Usage:
    python3 1_generate_ff_data.py
    python3 1_generate_ff_data.py --datasets California_Housing,Diabetes
    python3 1_generate_ff_data.py --delta_factor 1.5
"""

import argparse, functools, io, os, zipfile, urllib.request
import numpy as np
from sklearn.preprocessing import StandardScaler

# ─── Seed & Hyperparameters ─────────────────────────────────────────────────

SEED   = 42
np.random.seed(SEED)


def seed_list(n: int) -> list:
    """Seeds of a multi-seed run: SEED, SEED+1, ... (SEED itself is the legacy single run)."""
    return [SEED + i for i in range(max(1, int(n)))]


def seed_suffix(seed: int) -> str:
    """File-name suffix of a seed: empty for the base seed so legacy names stay valid."""
    return "" if seed == SEED else f"_s{seed}"

SEEDS = [SEED]   # set from --seeds in main(); generate_ff_dataset() writes one split per seed

SPLIT        = 0.20
CV_FACTOR_MIN = 0.5  # clamp bounds for the CV-adaptive delta_factor
CV_FACTOR_MAX = 1.5
CALIBRATION_HIDDEN = 64  # mirrors HIDDEN[0] in 2_train_ff_regression.py, used by adaptive_theta()
THETA_FLOOR = 2.0  # mirrors THETA in 2_train_ff_regression.py; calibrated theta below ln(2) collapses features

DATA_DIR = "data"


def adaptive_delta_factor(y_tr: np.ndarray) -> float:
    """delta_factor = 1 / (1 + CV), CV = std/|mean| of the raw (unstandardized)
    training targets, clamped to [CV_FACTOR_MIN, CV_FACTOR_MAX]."""
    cv = y_tr.std() / (abs(y_tr.mean()) + 1e-8)
    return float(np.clip(1.0 / (1.0 + cv), CV_FACTOR_MIN, CV_FACTOR_MAX))


def _l2_norm_rows(m: np.ndarray) -> np.ndarray:
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)


def adaptive_theta(X_train: np.ndarray, y_train_pos: np.ndarray, y_train_neg: np.ndarray,
                   seed: int = SEED) -> float:
    """Calibrate a per-dataset goodness threshold theta: project the L2-normalized
    layer-0 [x | y] inputs through a freshly He-initialized random layer of width
    CALIBRATION_HIDDEN (matching 2_train_ff_regression.py's first-layer init), then
    set theta to the midpoint between the resulting mean positive/negative goodness
    (G = sum(ReLU(.)**2)). Layer 0's vector is L2-normalized, so the label column's
    contribution -- and thus how naturally separable positive/negative goodness is --
    shrinks as in_size grows; calibrating per dataset avoids a single fixed theta
    accidentally being unreachable (too high) or trivial (too low) across datasets.
    The result is floored at THETA_FLOOR: for theta below ln(2) the equilibrium
    goodness of indistinguishable inputs is at or below zero, which shrinks the layer's
    activations and collapses the features (high-dimensional, low-separability datasets)."""
    fan_in = X_train.shape[1] + 1
    rng = np.random.default_rng(seed)
    W0 = rng.standard_normal((fan_in, CALIBRATION_HIDDEN)) * np.sqrt(2.0 / fan_in)

    a_pos = _l2_norm_rows(np.concatenate([X_train, y_train_pos.reshape(-1, 1)], axis=1))
    g_pos = np.sum(np.maximum(0.0, a_pos @ W0) ** 2, axis=1)

    g_neg = np.concatenate([
        np.sum(np.maximum(0.0, _l2_norm_rows(
            np.concatenate([X_train, y_train_neg[:, k].reshape(-1, 1)], axis=1)) @ W0) ** 2, axis=1)
        for k in range(y_train_neg.shape[1])
    ])

    return float(max(THETA_FLOOR, (g_pos.mean() + g_neg.mean()) / 2.0))


# ─── Synthetic fallback ──────────────────────────────────────────────────────

# ─── Dataset loaders (identical to fo_basic/forward_once_regression_multiple.py) ──

def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


# Local datasets, resolved relative to this project folder (not the working directory)
_HERE = os.path.dirname(os.path.abspath(__file__))
MACHINE_TOOL_WEAR_CSV = os.path.join(_HERE, "..", "legacy", "prior_research", "ff_playground", "src",
                                     "datasets_csv", "machine_tool_wear.csv")
UJI_INDOOR_LOC_CSV    = os.path.join(_HERE, "..", "datasets", "UJIIndoorLoc", "trainingData.csv")
UJI_TEST_CSV = os.path.join(_HERE, "..", "datasets", "UJIIndoorLoc", "validationData.csv")
UJI_NAME = "UJIIndoorLoc"


@functools.lru_cache(maxsize=None)
def _uji_test_arrays():
    """validationData.csv: the held-out UJI test set (same columns as trainingData.csv)."""
    import pandas as pd
    df = pd.read_csv(UJI_TEST_CSV)
    X = df[[f"WAP{i:03d}" for i in range(1, 521)]].values.astype(np.float64)
    X[X == 100] = -105.0
    return X, df[["LONGITUDE", "LATITUDE"]].values.astype(np.float64)


def uji_test(dname: str, oname: str):
    """Fixed test set ``(X_te, y_te)`` of one UJI output, or None for the seeded 80/20 protocol."""
    if dname != UJI_NAME:
        return None
    X, Y = _uji_test_arrays()
    return X, Y[:, ["Longitude", "Latitude"].index(oname)]


def load_diabetes():
    """10 features | Target: disease progression (scaled)"""
    try:
        from sklearn.datasets import load_diabetes as _ld
        d = _ld()
        print("  Diabetes: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        raise RuntimeError(f"Diabetes: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_energy_efficiency():
    """8 features | Targets: Heating Load (Y1), Cooling Load (Y2)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00242/ENB2012_data.xlsx")
    try:
        import pandas as pd
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="openpyxl")
        X  = df.iloc[:, :8].values.astype(np.float64)
        Y  = df.iloc[:, 8:10].values.astype(np.float64)
        print("  Energy Efficiency: loaded via UCI")
        return X, Y
    except Exception as e:
        raise RuntimeError(f"Energy Efficiency: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_superconductivity():
    """81 features | Target: critical temperature"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00464/superconduct.zip")
    try:
        import pandas as pd
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("train.csv") as f:
            df = pd.read_csv(f)
        X = df.iloc[:, :-1].values.astype(np.float64)
        y = df.iloc[:, -1].values.astype(np.float64)
        print("  Superconductivity: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(f"Superconductivity: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_california_housing():
    """8 features | Target: median house value (MedHouseVal, in $100,000s)"""
    try:
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        print("  California Housing: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        raise RuntimeError(f"California Housing: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_concrete():
    """8 features | Target: compressive strength (MPa)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/concrete/compressive/Concrete_Data.xls")
    try:
        import pandas as pd
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="xlrd")
        X  = df.iloc[:, :8].values.astype(np.float64)
        y  = df.iloc[:, 8].values.astype(np.float64)
        print("  Concrete: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(f"Concrete: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_airfoil():
    """5 features | Target: sound pressure level (dB)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00291/airfoil_self_noise.dat")
    try:
        import pandas as pd
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep="\t", header=None)
        X  = df.iloc[:, :5].values.astype(np.float64)
        y  = df.iloc[:, 5].values.astype(np.float64)
        print("  Airfoil: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(f"Airfoil: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_wine_quality():
    """11 features | Target: wine quality (0-10)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/wine-quality/winequality-red.csv")
    try:
        import pandas as pd
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=";")
        X  = df.iloc[:, :11].values.astype(np.float64)
        y  = df.iloc[:, 11].values.astype(np.float64)
        print("  Wine Quality: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(f"Wine Quality: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_bike_sharing():
    """12 features | Target: number of bike rentals (cnt)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00275/Bike-Sharing-Dataset.zip")
    try:
        import pandas as pd
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("hour.csv") as f:
            df = pd.read_csv(f)
        feats = ["season", "yr", "mnth", "hr", "holiday", "weekday",
                 "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
        X = df[feats].values.astype(np.float64)
        y = df["cnt"].values.astype(np.float64)
        print("  Bike Sharing: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(f"Bike Sharing: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_auto_mpg():
    """7 features | Target: fuel consumption (mpg)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/auto-mpg/auto-mpg.data")
    try:
        import pandas as pd
        cols = ["mpg", "cylinders", "displacement", "horsepower", "weight",
                "acceleration", "model_year", "origin", "car_name"]
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=r"\s+",
                         names=cols, na_values="?")
        df = df.drop(columns=["car_name"]).dropna()
        feat_cols = ["cylinders", "displacement", "horsepower", "weight",
                     "acceleration", "model_year", "origin"]
        X = df[feat_cols].values.astype(np.float64)
        y = df["mpg"].values.astype(np.float64)
        print("  Auto MPG: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(f"Auto MPG: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_appliances_energy():
    """27 features | target: appliance energy use (Wh)"""
    url = ("https://archive.ics.uci.edu/static/public/374"
           "/appliances+energy+prediction.zip")
    try:
        import pandas as pd
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("energydata_complete.csv") as f:
            df = pd.read_csv(f)
        y = df["Appliances"].values.astype(np.float64)
        X = df.drop(columns=["date", "Appliances"]).values.astype(np.float64)
        print("  Appliances Energy: loaded via UCI")
        return X, y
    except Exception as e:
        raise RuntimeError(f"Appliances Energy: download or parse failed, refusing a synthetic fallback ({e})") from e


def load_machine_tool_wear():
    """151 features | target: tool flank wear Vb (mm)
    Two columns (CV3.X_SK, CV3.X_KURT) are missing in 571 of 2054 rows and are dropped."""
    import pandas as pd
    df = pd.read_csv(MACHINE_TOOL_WEAR_CSV)
    y = df["Vb"].values.astype(np.float64)
    X = df.drop(columns=["Vb"]).dropna(axis=1).values.astype(np.float64)
    print("  Machine Tool Wear: loaded from local CSV")
    return X, y


def load_uji_indoor_loc():
    """520 features | targets: LONGITUDE, LATITUDE (UTM metres) -> 2 separate networks
    WAP RSSI features: 100 = access point not detected, replaced by -105 (below the weakest -104 dBm)."""
    import pandas as pd
    df = pd.read_csv(UJI_INDOOR_LOC_CSV)
    X = df[[f"WAP{i:03d}" for i in range(1, 521)]].values.astype(np.float64)
    X[X == 100] = -105.0
    Y = df[["LONGITUDE", "LATITUDE"]].values.astype(np.float64)
    print("  UJIIndoorLoc: loaded from local CSV")
    return X, Y


# ─── Positive/Negative Split Generation ──────────────────────────────────────

def _generate_one(X: np.ndarray, y: np.ndarray, dname: str, oname: str,
                  delta_factor: float = None, theta: float = None, seed: int = SEED) -> str:
    """Same 80/20 split + StandardScaler/target-standardization run_experiment(), 
    then adds two Distance-Aware negatives per training sample and writes a .npz 
    to data/. If delta_factor is None, it is derived per dataset/output from the
    coefficient of variation of the standardized training targets. If theta is
    None, it is calibrated per dataset/output via adaptive_theta()."""
    test   = uji_test(dname, oname)
    rng    = np.random.default_rng(seed)
    if test is None:   # seeded 80/20 split of the whole dataset
        idx    = rng.permutation(len(X))
        n_test = int(len(X) * SPLIT)
        X_te, y_te = X[idx[:n_test]],  y[idx[:n_test]]
        X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]
    else:              # UJIIndoorLoc: trainingData.csv trains, validationData.csv tests
        X_tr, y_tr = X, y
        X_te, y_te = test

    sc   = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    if test is None:   # target standardised with the training mean / std
        ym   = y_tr.mean()
        ys   = y_tr.std() + 1e-8
    else:              # target min-max scaled to [0, 1] with the training minimum and range
        ym   = y_tr.min()
        ys   = y_tr.max() - y_tr.min() + 1e-8
    y_trs = (y_tr - ym) / ys
    y_tes = (y_te - ym) / ys

    auto_factor = delta_factor is None
    if auto_factor:
        delta_factor = adaptive_delta_factor(y_tr if test is None else y_trs)

    # Delta = delta_factor * std(y_train), measured in the same standardized
    # units the rest of the pipeline operates in (raw-unit datasets with a
    # wide target range therefore still get a proportionally wide raw-unit
    # margin, since ys itself already captures that scale).
    # Two negative samples; One perturbed upward and one downward per positive sample.
    delta = delta_factor * float(y_trs.std())
    y_train_neg = np.stack([y_trs + delta, y_trs - delta], axis=1)  # (n_train, 2)

    auto_theta = theta is None
    if auto_theta:
        theta = adaptive_theta(X_tr, y_trs, y_train_neg, seed=seed)

    os.makedirs(DATA_DIR, exist_ok=True)
    safe_oname = oname.replace(" ", "_")
    fname = os.path.join(DATA_DIR, f"{dname}_{safe_oname}_ff{seed_suffix(seed)}.npz")
    np.savez(fname,
             X_train=X_tr, y_train_pos=y_trs, y_train_neg=y_train_neg,
             X_test=X_te, y_test=y_tes,
             y_mean=ym, y_std=ys, delta=delta, theta=theta)
    factor_note = f"{delta_factor:.4f} (auto/CV)" if auto_factor else f"{delta_factor}"
    theta_note = f"{theta:.4f} (auto/calibrated)" if auto_theta else f"{theta}"
    print(f"  -> {dname}/{oname} (seed {seed}): n_train={len(X_tr)}  n_test={len(X_te)}  "
          f"in_size={X_tr.shape[1]}  delta={delta:.4f} (factor={factor_note})  theta={theta_note}")
    print(f"     saved: {fname}")
    return fname


def generate_ff_dataset(*args, **kwargs) -> str:
    """One split per seed in SEEDS (see --seeds); returns the base-seed file."""
    paths = [_generate_one(*args, seed=s, **kwargs) for s in SEEDS]
    return paths[0]


# ─── Main program ────────────────────────────────────────────────────────────

def main(args):
    global SEEDS
    SEEDS = seed_list(args.seeds)
    os.makedirs(DATA_DIR, exist_ok=True)
    dataset_filter = {n.strip() for n in args.datasets.split(",")} if args.datasets else None

    # (dataset name, loader function, [output labels])
    # For multi-output datasets: one separate .npz per output
    DATASETS = [
        ("California_Housing", load_california_housing, ["MedHouseVal"]),
        ("Diabetes",          load_diabetes,          ["Progress"]),
        ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
        ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
        ("Concrete",          load_concrete,          ["Compressive_Strength"]),
        ("Airfoil",           load_airfoil,           ["Sound_Pressure"]),
        ("Wine_Quality",      load_wine_quality,      ["Quality"]),
        ("Bike_Sharing",      load_bike_sharing,      ["Count"]),
        ("Auto_MPG",          load_auto_mpg,          ["MPG"]),
        ("Appliances_Energy", load_appliances_energy, ["Appliances"]),
        ("Machine_Tool_Wear", load_machine_tool_wear, ["Vb"]),
        ("UJIIndoorLoc",      load_uji_indoor_loc,    ["Longitude", "Latitude"]),
    ]

    delta_desc = (f"{args.delta_factor} * std(y_train)" if args.delta_factor is not None
                  else "auto (1 / (1 + CV), per dataset/output)")
    theta_desc = (f"{args.theta} (fixed)" if args.theta is not None
                  else "auto (calibrated via random-projection probe, per dataset/output)")
    print("=" * 62)
    print("  Distance-Aware Negative Sampling -- Dataset Generation")
    print(f"  Delta       : {delta_desc}  (standardized)")
    print(f"  Theta       : {theta_desc}")
    print(f"  Test share  : {SPLIT*100:.0f} %")
    print(f"  Output      : {DATA_DIR}/")
    print("=" * 62)

    for dname, loader, onames in DATASETS:
        if dataset_filter and dname not in dataset_filter:
            continue
        print(f"\n{'='*62}\n  Dataset: {dname}  (outputs: {onames})\n{'='*62}")
        X, Y = loader()
        # Multi-output: one .npz per output
        if isinstance(Y, np.ndarray) and Y.ndim == 2:
            for oi, oname in enumerate(onames):
                generate_ff_dataset(X, Y[:, oi], dname, oname,
                                    delta_factor=args.delta_factor, theta=args.theta)
        else:
            generate_ff_dataset(X, Y, dname, onames[0],
                                delta_factor=args.delta_factor, theta=args.theta)

    print(f"\n{'='*62}")
    print("  All datasets generated.")
    print(f"  Output in: {DATA_DIR}/")
    print("=" * 62)


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="1_generate_ff_data",
        description="Generate Positive/Negative Forward-Forward regression datasets "
                    "via Distance-Aware Negative Sampling.")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of seeds (SEED, SEED+1, ...); each gets its own split "
                         "(default: 1 = only the base seed)")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset names to generate (default: all)")
    ap.add_argument("--delta_factor", type=float, default=None,
                    help="margin Delta = delta_factor * std(y_train); if omitted, it is "
                         "derived per dataset/output from the coefficient of variation "
                         f"(clamped to [{CV_FACTOR_MIN}, {CV_FACTOR_MAX}])")
    ap.add_argument("--theta", type=float, default=None,
                    help="goodness threshold theta; if omitted, it is calibrated per "
                         "dataset/output via a random-projection probe (see adaptive_theta())")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
