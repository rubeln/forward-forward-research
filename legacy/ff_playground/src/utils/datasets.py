import io
import os
import zipfile
import urllib.request

import numpy as np
import pandas as pd

FETCH_CALIFORNIA_HOUSING = "fetch_california_housing"
DIABETES = "diabetes"
SUPERCONDUCTIVITY = "superconductivity"
CONCRETE = "concrete"
AIRFOIL = "airfoil"
WINE_QUALITY = "wine_quality"
BIKE_SHARING = "bike_sharing"
AUTO_MPG = "auto_mpg"
#APPLIANCES_ENERGY = "appliances_energy"
#MACHINE_TOOL_WEAR = "machine_tool_wear"
ENERGY_EFFICIENCY = "energy_efficiency"

# Display names used for the "Saves/<approach>/..." directories, matching the dataset
# names used in regression_datasets/forward_once_regression_multiple_optimized_LR.py.
APPROACH_NAMES = {
    FETCH_CALIFORNIA_HOUSING: "California_Housing",
    DIABETES: "Diabetes",
    SUPERCONDUCTIVITY: "Superconductivity",
    CONCRETE: "Concrete",
    AIRFOIL: "Airfoil",
    WINE_QUALITY: "Wine_Quality",
    BIKE_SHARING: "Bike_Sharing",
    AUTO_MPG: "Auto_MPG",
    #APPLIANCES_ENERGY: "Appliances_Energy",
    #MACHINE_TOOL_WEAR: "Machine_Tool_Wear",
    ENERGY_EFFICIENCY: "Energy_Efficiency",
}

# Datasets with more than one target column. Each entry maps the dataset key to the
# tuple of output/target column names it provides (mirroring the separate-network-per-
# output handling in regression_datasets/forward_once_regression_multiple_optimized_LR.py's
# `main()`). Single-output datasets and CSV paths are absent from this dict.
MULTI_OUTPUT_TARGETS = {
    ENERGY_EFFICIENCY: ("Heating_Load", "Cooling_Load"),
}

SEED = 42


def _fetch(url):
    """Download a URL's raw bytes with a browser-like User-Agent (UCI blocks the default)."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def _synth(n, p, seed=SEED, noise=0.3):
    """Linear regression with Gaussian noise; offline fallback if a UCI download fails."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    w = rng.standard_normal(p)
    y = X @ w + rng.standard_normal(n) * noise
    columns = [f"feature_{i}" for i in range(p)] + ["target"]
    return pd.DataFrame(np.column_stack([X, y]), columns=columns)


def _load_california_housing():
    """8 features | target: MedHouseVal (median house value, in $100,000s)."""
    from sklearn.datasets import fetch_california_housing
    return fetch_california_housing(as_frame=True).frame


def _load_diabetes():
    """10 features | target: quantitative measure of disease progression."""
    from sklearn.datasets import load_diabetes
    return load_diabetes(as_frame=True).frame


def _load_superconductivity():
    """81 features | target: critical_temp."""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00464/superconduct.zip")
    try:
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("train.csv") as f:
            return pd.read_csv(f)
    except Exception as e:
        print(f"  Superconductivity: falling back to synthetic data ({e})")
        return _synth(5000, 81)


def _load_concrete():
    """8 features | target: compressive strength (MPa)."""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/concrete/compressive/Concrete_Data.xls")
    try:
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="xlrd")
        df.columns = [f"feature_{i}" for i in range(8)] + ["target"]
        return df
    except Exception as e:
        print(f"  Concrete: falling back to synthetic data ({e})")
        return _synth(1030, 8)


def _load_airfoil():
    """5 features | target: scaled sound pressure level (dB)."""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00291/airfoil_self_noise.dat")
    try:
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep="\t", header=None)
        df.columns = [f"feature_{i}" for i in range(5)] + ["target"]
        return df
    except Exception as e:
        print(f"  Airfoil: falling back to synthetic data ({e})")
        return _synth(1503, 5)


def _load_wine_quality():
    """11 features | target: quality (0-10)."""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/wine-quality/winequality-red.csv")
    try:
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=";")
        return df.rename(columns={"quality": "target"})
    except Exception as e:
        print(f"  Wine Quality: falling back to synthetic data ({e})")
        return _synth(1599, 11)


def _load_bike_sharing():
    """12 features | target: cnt (total bike rental count)."""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00275/Bike-Sharing-Dataset.zip")
    feats = ["season", "yr", "mnth", "hr", "holiday", "weekday",
             "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
    try:
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("hour.csv") as f:
            df = pd.read_csv(f)
        return df[feats + ["cnt"]].rename(columns={"cnt": "target"})
    except Exception as e:
        print(f"  Bike Sharing: falling back to synthetic data ({e})")
        return _synth(17379, len(feats))


def _load_auto_mpg():
    """7 features | target: mpg (fuel consumption)."""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/auto-mpg/auto-mpg.data")
    cols = ["mpg", "cylinders", "displacement", "horsepower", "weight",
            "acceleration", "model_year", "origin", "car_name"]
    feat_cols = ["cylinders", "displacement", "horsepower", "weight",
                 "acceleration", "model_year", "origin"]
    try:
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=r"\s+", names=cols, na_values="?")
        df = df.drop(columns=["car_name"]).dropna()
        return df[feat_cols + ["mpg"]].rename(columns={"mpg": "target"})
    except Exception as e:
        print(f"  Auto MPG: falling back to synthetic data ({e})")
        return _synth(392, 7)


def _load_appliances_energy():
    """27 features | target: Appliances (energy use, in Wh)."""
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=374)
        X = dataset.data.features.drop(columns=["date"], errors="ignore")
        y = dataset.data.targets
        return pd.concat([X, y], axis=1).rename(columns={"Appliances": "target"})
    except Exception as e:
        print(f"  Appliances Energy Prediction: falling back to synthetic data ({e})")
        return _synth(19735, 27)


def _load_machine_tool_wear():
    """153 features | target: Vb (tool flank wear, in mm)."""
    path = os.path.join(os.path.dirname(__file__), "..", "datasets_csv", "machine_tool_wear.csv")
    return pd.read_csv(path).rename(columns={"Vb": "target"})


def _load_energy_efficiency():
    """8 features | targets: Heating_Load (Y1), Cooling_Load (Y2) -- multi-output."""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00242/ENB2012_data.xlsx")
    output_names = MULTI_OUTPUT_TARGETS[ENERGY_EFFICIENCY]
    try:
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="openpyxl")
        df = df.iloc[:, :10]
        df.columns = [f"feature_{i}" for i in range(8)] + list(output_names)
        return df
    except Exception as e:
        print(f"  Energy Efficiency: falling back to synthetic data ({e})")
        rng = np.random.default_rng(SEED)
        X = rng.standard_normal((768, 8))
        W = rng.standard_normal((8, len(output_names)))
        Y = X @ W + rng.standard_normal((768, len(output_names))) * 0.3
        columns = [f"feature_{i}" for i in range(8)] + list(output_names)
        return pd.DataFrame(np.column_stack([X, Y]), columns=columns)


_LOADERS = {
    FETCH_CALIFORNIA_HOUSING: _load_california_housing,
    DIABETES: _load_diabetes,
    SUPERCONDUCTIVITY: _load_superconductivity,
    CONCRETE: _load_concrete,
    AIRFOIL: _load_airfoil,
    WINE_QUALITY: _load_wine_quality,
    BIKE_SHARING: _load_bike_sharing,
    AUTO_MPG: _load_auto_mpg,
 #   APPLIANCES_ENERGY: _load_appliances_energy,
#    MACHINE_TOOL_WEAR: _load_machine_tool_wear,
    ENERGY_EFFICIENCY: _load_energy_efficiency,
}


def get_output_names(source):
    """Return the tuple of output/target column names for a multi-output dataset (e.g.
    ENERGY_EFFICIENCY -> ("Heating_Load", "Cooling_Load")), or (None,) for single-output
    datasets and CSV paths. Callers can loop over this uniformly for every dataset."""
    return MULTI_OUTPUT_TARGETS.get(source, (None,))


def load_raw_dataset(source, output_name=None):
    """Load a labeled regression dataset as a DataFrame with the target as the last column.

    If `source` is one of the known dataset keys (FETCH_CALIFORNIA_HOUSING, DIABETES,
    SUPERCONDUCTIVITY, CONCRETE, AIRFOIL, WINE_QUALITY, BIKE_SHARING, AUTO_MPG,
    APPLIANCES_ENERGY, ENERGY_EFFICIENCY), it is fetched via sklearn, downloaded from the
    UCI Machine Learning Repository, or fetched via `ucimlrepo` (falling back to synthetic
    data if the download fails), matching the loaders in
    regression_datasets/forward_once_regression_multiple_optimized_LR.py.
    MACHINE_TOOL_WEAR loads the local `datasets_csv/machine_tool_wear.csv` file.

    For multi-output datasets (see MULTI_OUTPUT_TARGETS/get_output_names), `output_name`
    selects which single target column to keep as the last column (the other target
    columns are dropped); it defaults to the first output when omitted. This mirrors the
    reference script's per-output separate-network handling.

    Any other value of `source` is treated as a path to a CSV file and read the same way
    the pipeline always has (last column is the target).
    """
    loader = _LOADERS.get(source)
    if loader is None:
        return pd.read_csv(source, na_values='?', comment='\t', sep=',', header=0)

    df = loader()
    output_names = MULTI_OUTPUT_TARGETS.get(source)
    if output_names is not None:
        if output_name is None:
            output_name = output_names[0]
        elif output_name not in output_names:
            raise ValueError(f"{source!r} has no output {output_name!r}; expected one of {output_names}")
        feature_columns = [c for c in df.columns if c not in output_names]
        df = df[feature_columns + [output_name]]
    return df


def get_approach_name(source, output_name=None):
    """Return the display name to use for the "Saves/<approach>/..." directory for a
    given dataset_params.original_dataset_path value. Known dataset keys map to a fixed
    name; a CSV path falls back to the file's base name (without extension). For
    multi-output datasets, `output_name` (defaulting to the first output) is appended
    """
    if source not in APPROACH_NAMES:
        return os.path.splitext(os.path.basename(source))[0]
    base = APPROACH_NAMES[source]
    output_names = MULTI_OUTPUT_TARGETS.get(source)
    if output_names is not None:
        if output_name is None:
            output_name = output_names[0]
        base = f"{base}_{output_name}"
    return base
