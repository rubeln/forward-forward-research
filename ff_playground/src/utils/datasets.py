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
APPLIANCES_ENERGY = "appliances_energy"
MACHINE_TOOL_WEAR = "machine_tool_wear"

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
    APPLIANCES_ENERGY: "Appliances_Energy",
    MACHINE_TOOL_WEAR: "Machine_Tool_Wear",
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


_LOADERS = {
    FETCH_CALIFORNIA_HOUSING: _load_california_housing,
    DIABETES: _load_diabetes,
    SUPERCONDUCTIVITY: _load_superconductivity,
    CONCRETE: _load_concrete,
    AIRFOIL: _load_airfoil,
    WINE_QUALITY: _load_wine_quality,
    BIKE_SHARING: _load_bike_sharing,
    AUTO_MPG: _load_auto_mpg,
    APPLIANCES_ENERGY: _load_appliances_energy,
    MACHINE_TOOL_WEAR: _load_machine_tool_wear,
}


def load_raw_dataset(source):
    """Load a labeled regression dataset as a DataFrame with the target as the last column.

    If `source` is one of the known dataset keys (FETCH_CALIFORNIA_HOUSING, DIABETES,
    SUPERCONDUCTIVITY, CONCRETE, AIRFOIL, WINE_QUALITY, BIKE_SHARING, AUTO_MPG,
    APPLIANCES_ENERGY), it is fetched via sklearn, downloaded from the UCI Machine
    Learning Repository, or fetched via `ucimlrepo` (falling back to synthetic data if
    the download fails), matching the loaders in
    regression_datasets/forward_once_regression_multiple_optimized_LR.py.
    MACHINE_TOOL_WEAR loads the local `datasets_csv/machine_tool_wear.csv` file.

    Any other value of `source` is treated as a path to a CSV file and read the same way
    the pipeline always has (last column is the target).
    """
    loader = _LOADERS.get(source)
    if loader is not None:
        return loader()

    return pd.read_csv(source, na_values='?', comment='\t', sep=',', header=0)


def get_approach_name(source):
    """Return the display name to use for the "Saves/<approach>/..." directory for a
    given dataset_params.original_dataset_path value. Known dataset keys map to a fixed
    name; a CSV path falls back to the file's base name (without extension)."""
    if source in APPROACH_NAMES:
        return APPROACH_NAMES[source]
    return os.path.splitext(os.path.basename(source))[0]
