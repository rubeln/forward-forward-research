"""
Forward-Once vs. Adam – Regression Benchmark (Datasets 3–13)
============================================================
 3. Diabetes            (sklearn)   10 features  1 output
 4. Energy Efficiency   (UCI)        8 features  2 outputs -> 2 separate networks
 5. Superconductivity   (UCI)       81 features  1 output
 6. Concrete            (UCI)        8 features  1 output
 7. Airfoil             (UCI)        5 features  1 output
 8. Wine Quality        (UCI)       11 features  1 output
 9. Bike Sharing        (UCI)       12 features  1 output
10. Auto MPG            (UCI)        7 features  1 output
11. Appliances Energy   (UCI)       27 features  1 output
12. Machine Tool Wear   (local CSV) 151 features  1 output
13. UJIIndoorLoc        (local CSV) 520 features  2 outputs -> 2 separate networks

Architecture (same for Forward-Once and Adam):
    input -> 64 -> 32 -> 16 -> 1  (ReLU hidden layers, linear output)

Forward-Once: exactly the same goodness learning rule as in forward_once_california.py
Adam:         standard backpropagation with the Adam optimizer (lr=1e-3)

Plots:  results_plots/<dataset>_<output>_mse.png
        (Forward-Once train/test vs. Adam train/test over 200 episodes)

Dependencies:
    pip install numpy scikit-learn matplotlib pandas openpyxl xlrd

Local data: Machine Tool Wear reads ../legacy/ff_playground/src/datasets_csv/machine_tool_wear.csv,
UJIIndoorLoc reads ../datasets/UJIIndoorLoc/trainingData.csv.
"""

import argparse, copy, functools, io, os, pickle, zipfile, urllib.request
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from perf_tracker import PerfRun, count_flops, peak_bytes

# ─── Seed & Hyperparameters ──────────────────────────────────────────────────

SEED      = 42
np.random.seed(SEED)


def seed_list(n: int) -> list:
    """Seeds of a multi-seed run: SEED, SEED+1, ... (SEED itself is the legacy single run)."""
    return [SEED + i for i in range(max(1, int(n)))]


def seed_suffix(seed: int) -> str:
    """File-name suffix of a seed: empty for the base seed so legacy names stay valid."""
    return "" if seed == SEED else f"_s{seed}"

HIDDEN    = [64, 32, 16]   # Hidden layers (identical for FO & Adam)
MAX_EP    = 200
SPLIT     = 0.20

# Forward-Once
LR_FO     = 0.8e-3
LR_OUT    = 0.8e-2
GRAD_CLIP = 1.0

# Adam
ADAM_LR   = 1e-3
B1, B2    = 0.9, 0.999
EPS_ADAM  = 1e-8

OUT_DIR   = "results_plots"
MODELS_DIR = "trained_models"  # Directory to save best (lowest test-MSE) models
PROJECT   = "fo_basic"

_HERE = os.path.dirname(os.path.abspath(__file__))
MACHINE_TOOL_WEAR_CSV = os.path.join(_HERE, "..", "legacy", "ff_playground", "src",
                                     "datasets_csv", "machine_tool_wear.csv")
UJI_INDOOR_LOC_CSV    = os.path.join(_HERE, "..", "datasets", "UJIIndoorLoc", "trainingData.csv")
UJI_TEST_CSV          = os.path.join(_HERE, "..", "datasets", "UJIIndoorLoc", "validationData.csv")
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

VALID_MODES = ("forward_once", "adam") # "adam"
MODES = list(VALID_MODES)  # default: train both; override via --modes


# ─── Helper functions ────────────────────────────────────────────────────────

def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-8)

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)

def bias_norm(h: np.ndarray) -> np.ndarray:
    """Appends a bias neuron (value 1) and applies L2 normalization."""
    return l2_norm(np.append(h, 1.0))


# ─── Forward-Once Regressor ─────────────────────────────────────────────────

class ForwardOnceRegressor:
    """
    Exactly the same learning rule as in the California Housing example,
    parameterized via in_size:

      Architecture:  in_size -> 64 -> 32 -> 16 -> 1  (linear output neuron)

      Each hidden layer l:
        Append bias neuron + L2-normalize -> goodness update proportional to the error e:
          W[l] -= lr_fo * e * 2 * outer(h_in_norm, h * relu'(z))

      Output neuron (linear, delta learning rule):
          y_pred  = w_out . h_last_norm + b_out
          w_out  -= lr_out * clip(e) * h_last_norm
          b_out  -= lr_out * clip(e)
    """

    def __init__(self, in_size: int, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.sizes = [in_size] + HIDDEN        # e.g. [10, 64, 32, 16]
        self.nh    = len(self.sizes) - 1
        self.W: list = []
        for l in range(self.nh):
            fi = self.sizes[l] + 1             # +1 for built-in bias neuron
            fo = self.sizes[l + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
        out_in = self.sizes[-1] + 1
        self.w_out = rng.standard_normal(out_in) * np.sqrt(2.0 / out_in)
        self.b_out = 0.0

    def _forward(self, x: np.ndarray):
        h_n = bias_norm(x)
        h_ins, acts, zs = [h_n.copy()], [], []
        for l in range(self.nh):
            z = h_n @ self.W[l]
            h = relu(z)
            zs.append(z)
            acts.append(h.copy())
            h_n = bias_norm(h)
            h_ins.append(h_n.copy())
        y_pred = float(np.dot(self.w_out, h_ins[-1]) + self.b_out)
        return y_pred, acts, zs, h_ins

    def predict(self, x: np.ndarray) -> float:
        return self._forward(x)[0]

    def train_sample(self, x: np.ndarray, y_true: float):
        y_pred, acts, zs, h_ins = self._forward(x)
        e = y_pred - float(y_true)
        for l in range(self.nh):
            rmask = (zs[l] > 0.0).astype(np.float64)
            d     = e * 2.0 * acts[l] * rmask
            dn    = np.linalg.norm(d)
            if dn > GRAD_CLIP:
                d *= GRAD_CLIP / dn
            self.W[l] -= LR_FO * np.outer(h_ins[l], d)
            
        # Local head update
        ec = np.clip(e, -GRAD_CLIP, GRAD_CLIP)
        self.w_out -= LR_OUT * ec * h_ins[-1]
        self.b_out -= LR_OUT * ec


# ─── Adam Backprop Regressor ─────────────────────────────────────────────────

class AdamRegressor:
    """
    Standard backpropagation with the Adam optimizer.
    Same architecture as ForwardOnceRegressor:
      in_size -> 64 -> 32 -> 16 -> 1  (ReLU hidden layers, linear output)
    No L2 normalization, no bias-as-neuron – classic b vectors.
    Online training (1 sample per update), t counts across all steps.
    """

    def __init__(self, in_size: int, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.sizes = [in_size] + HIDDEN + [1]  # e.g. [10, 64, 32, 16, 1]
        self.nl    = len(self.sizes) - 1
        self.W, self.b = [], []
        for l in range(self.nl):
            fi, fo = self.sizes[l], self.sizes[l + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            self.b.append(np.zeros(fo))
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t  = 0

    def _forward(self, x: np.ndarray):
        acts = [x.copy()]
        zs   = []
        h    = x.copy()
        for l in range(self.nl):
            z = h @ self.W[l] + self.b[l]
            zs.append(z)
            h = relu(z) if l < self.nl - 1 else z   # last layer: linear
            acts.append(h.copy())
        return float(acts[-1][0]), acts, zs

    def predict(self, x: np.ndarray) -> float:
        return self._forward(x)[0]

    def train_sample(self, x: np.ndarray, y_true: float):
        y_pred, acts, zs = self._forward(x)
        self.t += 1
        # dL/d_output = (y_pred - y_true)  for L = 0.5*(y_pred-y_true)^2
        delta = np.array([y_pred - float(y_true)])

        for l in reversed(range(self.nl)):
            dW = np.outer(acts[l], delta)    # gradient W[l]
            db = delta.copy()                # gradient b[l]
            if l > 0:
                # Gradient towards the input: through the ReLU of the previous layer
                delta  = delta @ self.W[l].T
                delta *= (zs[l - 1] > 0).astype(np.float64)   # ReLU'

            # Adam moment estimates
            t = self.t
            self.mW[l] = B1 * self.mW[l] + (1 - B1) * dW
            self.vW[l] = B2 * self.vW[l] + (1 - B2) * dW ** 2
            self.mb[l] = B1 * self.mb[l] + (1 - B1) * db
            self.vb[l] = B2 * self.vb[l] + (1 - B2) * db ** 2
            # Bias correction
            mWh = self.mW[l] / (1.0 - B1 ** t)
            vWh = self.vW[l] / (1.0 - B2 ** t)
            mbh = self.mb[l] / (1.0 - B1 ** t)
            vbh = self.vb[l] / (1.0 - B2 ** t)
            # Parameter update
            self.W[l] -= ADAM_LR * mWh / (np.sqrt(vWh) + EPS_ADAM)
            self.b[l] -= ADAM_LR * mbh / (np.sqrt(vbh) + EPS_ADAM)


# ─── Synthetic fallback ──────────────────────────────────────────────────

# ─── Dataset loaders ────────────────────────────────────────────────────────

def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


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
    """8 features | Target: median house prices (MedHouseVal, in $100,000s)"""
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
    """11 features | Target: wine quality (0–10)"""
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
    """27 features | Target: appliance energy use (Wh)"""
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
    """151 features | Target: tool flank wear Vb (mm)
    Two columns (CV3.X_SK, CV3.X_KURT) are missing in 571 of 2054 rows and are dropped."""
    import pandas as pd
    df = pd.read_csv(MACHINE_TOOL_WEAR_CSV)
    y = df["Vb"].values.astype(np.float64)
    X = df.drop(columns=["Vb"]).dropna(axis=1).values.astype(np.float64)
    print("  Machine Tool Wear: loaded from local CSV")
    return X, y


def load_uji_indoor_loc():
    """520 features | Targets: LONGITUDE, LATITUDE (UTM metres) -> 2 separate networks
    WAP RSSI features: 100 = access point not detected, replaced by -105 (below the weakest -104 dBm)."""
    import pandas as pd
    df = pd.read_csv(UJI_INDOOR_LOC_CSV)
    X = df[[f"WAP{i:03d}" for i in range(1, 521)]].values.astype(np.float64)
    X[X == 100] = -105.0
    Y = df[["LONGITUDE", "LATITUDE"]].values.astype(np.float64)
    print("  UJIIndoorLoc: loaded from local CSV")
    return X, Y


# ─── Performance tracking (FLOPs & memory) ─────────────────────────────────

def _probe(model, x: np.ndarray, y: float) -> dict:
    """Measures FLOPs/peak memory per update (1 sample) and per inference (1 sample) on copies."""
    step  = lambda m, a, b: m.train_sample(a, b)   # noqa: E731
    infer = lambda m, a: m.predict(a)              # noqa: E731
    return {"step": count_flops(step, model, x, y),
            "infer": count_flops(infer, model, x),
            "peak": {"train_step": peak_bytes(step, model, x, y),
                     "inference": peak_bytes(infer, model, x)}}


# ─── Training & Plotting ─────────────────────────────────────────────────────

def run_experiment(X: np.ndarray, y: np.ndarray,
                   dname: str, oname: str, modes=MODES, seed: int = SEED):
    """
    Trains the models selected in `modes` ("forward_once", "adam", or both)
    for MAX_EP episodes each on one dataset and saves a comparison PNG plot.
    """
    unknown = set(modes) - set(VALID_MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {VALID_MODES}")
    rng    = np.random.default_rng(seed)
    test   = uji_test(dname, oname)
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
        ym = y_tr.mean()
        ys = y_tr.std() + 1e-8
    else:              # target min-max scaled to [0, 1] with the training minimum and range
        ym = y_tr.min()
        ys = y_tr.max() - y_tr.min() + 1e-8
    y_trs = (y_tr - ym) / ys
    y_tes = (y_te - ym) / ys

    in_sz = X_tr.shape[1]
    tag   = f"{dname}/{oname}"
    arch  = f"{in_sz}→" + "→".join(str(h) for h in HIDDEN) + "→1"

    print(f"\n  Architecture: {arch}  |  n_train={len(X_tr)}  n_test={len(X_te)}")

    fo_tr_hist, fo_te_hist = [], []
    ad_tr_hist, ad_te_hist = [], []
    best_fo_test_mse, best_fo_epoch, best_fo_state = float("inf"), 0, None
    best_ad_test_mse, best_ad_epoch, best_ad_state = float("inf"), 0, None

    # ── Forward-Once ──────────────────────────────────────────────────────
    if "forward_once" in modes:
        fo     = ForwardOnceRegressor(in_sz, seed)
        rng_fo = np.random.default_rng(seed + 1)

        print(f"\n  [Forward-Once] {tag}")
        perf_fo = PerfRun(PROJECT, dname, oname, "forward_once", arch,
                           data=(X_tr, y_trs, X_te, y_tes))
        probe_fo = _probe(fo, X_tr[0], y_trs[0])
        for ep in range(1, MAX_EP + 1):
            perm = rng_fo.permutation(len(X_tr))
            for i in perm:
                fo.train_sample(X_tr[i], y_trs[i])
            pt = np.array([fo.predict(x) for x in X_tr])
            pv = np.array([fo.predict(x) for x in X_te])
            perf_fo.add("train", probe_fo["step"], len(X_tr))
            perf_fo.add("eval", probe_fo["infer"], len(X_tr) + len(X_te))
            perf_fo.end_epoch(ep)
            fo_tr_hist.append(float(np.mean((pt - y_trs) ** 2)))
            fo_te_hist.append(float(np.mean((pv - y_tes) ** 2)))
            if fo_te_hist[-1] < best_fo_test_mse:
                best_fo_test_mse, best_fo_epoch = fo_te_hist[-1], ep
                best_fo_state = copy.deepcopy(fo)
            if ep == 1 or ep % 50 == 0:
                print(f"    ep {ep:>3d}/{MAX_EP}  |  Train={fo_tr_hist[-1]:.4f}"
                      f"  Test={fo_te_hist[-1]:.4f}")
        print(f"  -> Forward-Once best checkpoint: epoch {best_fo_epoch}/{MAX_EP}"
              f"  (Test MSE={best_fo_test_mse:.4f})")
        if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
            perf_fo.finish(best_fo_state, inference=probe_fo["infer"],
                           peak=probe_fo["peak"],
                           extra={"epochs_run": MAX_EP, "best_epoch": best_fo_epoch,
                                  "n_updates": MAX_EP * len(X_tr), "batch_size": 1})

    # ── Adam ──────────────────────────────────────────────────────────────
    if "adam" in modes:
        ad      = AdamRegressor(in_sz, seed)
        rng_ad  = np.random.default_rng(seed + 1)   # same order as FO

        print(f"\n  [Adam] {tag}")
        perf_ad = PerfRun(PROJECT, dname, oname, "adam", arch,
                           data=(X_tr, y_trs, X_te, y_tes))
        probe_ad = _probe(ad, X_tr[0], y_trs[0])
        for ep in range(1, MAX_EP + 1):
            perm = rng_ad.permutation(len(X_tr))
            for i in perm:
                ad.train_sample(X_tr[i], y_trs[i])
            pt = np.array([ad.predict(x) for x in X_tr])
            pv = np.array([ad.predict(x) for x in X_te])
            perf_ad.add("train", probe_ad["step"], len(X_tr))
            perf_ad.add("eval", probe_ad["infer"], len(X_tr) + len(X_te))
            perf_ad.end_epoch(ep)
            ad_tr_hist.append(float(np.mean((pt - y_trs) ** 2)))
            ad_te_hist.append(float(np.mean((pv - y_tes) ** 2)))
            if ad_te_hist[-1] < best_ad_test_mse:
                best_ad_test_mse, best_ad_epoch = ad_te_hist[-1], ep
                best_ad_state = copy.deepcopy(ad)
            if ep == 1 or ep % 50 == 0:
                print(f"    ep {ep:>3d}/{MAX_EP}  |  Train={ad_tr_hist[-1]:.4f}"
                      f"  Test={ad_te_hist[-1]:.4f}")
        print(f"  -> Adam best checkpoint: epoch {best_ad_epoch}/{MAX_EP}"
              f"  (Test MSE={best_ad_test_mse:.4f})")
        if seed == SEED:
            perf_ad.finish(best_ad_state, inference=probe_ad["infer"],
                           peak=probe_ad["peak"],
                           extra={"epochs_run": MAX_EP, "best_epoch": best_ad_epoch,
                                  "n_updates": MAX_EP * len(X_tr), "batch_size": 1})

    # ── Plot (only the trained mode(s)) ───────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    eps = list(range(1, MAX_EP + 1))

    fig, ax = plt.subplots(figsize=(10, 5))
    title = " vs. ".join("Forward-Once" if m == "forward_once" else "Adam" for m in modes)
    fig.suptitle(f"{title}  –  {dname}  ({oname})", fontsize=13, fontweight="bold")

    info_lines = []
    if "forward_once" in modes:
        ax.plot(eps, fo_tr_hist, color="#3a86ff", lw=1.8, label="Forward-Once  Train")
        ax.plot(eps, fo_te_hist, color="#3a86ff", lw=1.8, ls="--", label="Forward-Once  Test")
        info_lines.append(f"FO   final  Train={fo_tr_hist[-1]:.4f}  Test={fo_te_hist[-1]:.4f}")
    if "adam" in modes:
        ax.plot(eps, ad_tr_hist, color="#ff6b6b", lw=1.8, label="Adam  Train")
        ax.plot(eps, ad_te_hist, color="#ff6b6b", lw=1.8, ls="--", label="Adam  Test")
        info_lines.append(f"Adam final  Train={ad_tr_hist[-1]:.4f}  Test={ad_te_hist[-1]:.4f}")

    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("MSE  (standardized targets)", fontsize=11)
    ax.set_title(f"MSE over {MAX_EP} episodes  |  Architecture: {arch}",
                 fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.text(0.02, 0.97, "\n".join(info_lines), transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9))

    plt.tight_layout()
    safe_oname = oname.replace(" ", "_")
    fname = os.path.join(OUT_DIR, f"{dname}_{safe_oname}_mse{seed_suffix(seed)}.png")
    fig.savefig(fname, dpi=150)
    plt.close()
    print(f"\n  -> Plot saved: {fname}")

    # ── Save best (lowest test-MSE) checkpoints for the trained mode(s) ──
    os.makedirs(MODELS_DIR, exist_ok=True)
    if "forward_once" in modes:
        fo_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_forward_once{seed_suffix(seed)}.pkl")
        with open(fo_path, "wb") as f:
            pickle.dump(best_fo_state, f)
        print(f"  -> Forward-Once model saved: {fo_path}")

    if "adam" in modes:
        ad_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_adam{seed_suffix(seed)}.pkl")
        with open(ad_path, "wb") as f:
            pickle.dump(best_ad_state, f)
        print(f"  -> Adam model saved: {ad_path}")


# ─── Main program ───────────────────────────────────────────────────────────

def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",")]
    unknown = set(modes) - set(VALID_MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {VALID_MODES}")

    # (dataset name, loader function, [output labels])
    # For multi-dimensional outputs: one separate experiment per label
    DATASETS = [
        ("Diabetes",          load_diabetes,          ["Progress"]),
        ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
        ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
        ("Concrete",          load_concrete,          ["Compressive_Strength"]),
        ("Airfoil",           load_airfoil,           ["Sound_Pressure"]),
        ("Wine_Quality",      load_wine_quality,      ["Quality"]),
        ("Bike_Sharing",      load_bike_sharing,      ["Count"]),
        ("Auto_MPG",          load_auto_mpg,          ["MPG"]),
        ("California_Housing", load_california_housing, ["MedHouseVal"]),
        ("Appliances_Energy", load_appliances_energy, ["Appliances"]),
        ("Machine_Tool_Wear", load_machine_tool_wear, ["Vb"]),
        ("UJIIndoorLoc",      load_uji_indoor_loc,    ["Longitude", "Latitude"]),
    ]

    print("=" * 62)
    print("  Forward-Once vs. Adam – Regression Benchmark")
    print(f"  Architecture: input -> {' -> '.join(str(h) for h in HIDDEN)} -> 1")
    print(f"  Episodes    : {MAX_EP}   |   Test fraction : {SPLIT*100:.0f} %")
    print(f"  Modes       : {modes}")
    if "forward_once" in modes:
        print(f"  FO  lr_fo={LR_FO}  lr_out={LR_OUT}")
    if "adam" in modes:
        print(f"  Adam lr={ADAM_LR}  b1={B1}  b2={B2}")
    print(f"  Output      : {OUT_DIR}/")
    print("=" * 62)

    for dname, loader, onames in DATASETS:
        print(f"\n{'='*62}")
        print(f"  Dataset: {dname}  (outputs: {onames})")
        print(f"{'='*62}")
        X, Y = loader()
        # Multi-dimensional output: one network per output
        if isinstance(Y, np.ndarray) and Y.ndim == 2:
            for oi, oname in enumerate(onames):
                for seed in seed_list(args.seeds):
                    print(f"\n  --- seed {seed} ({args.seeds} seed(s) in total) ---")
                    run_experiment(X, Y[:, oi], dname, oname, modes=modes, seed=seed)
        else:
            for seed in seed_list(args.seeds):
                print(f"\n  --- seed {seed} ({args.seeds} seed(s) in total) ---")
                run_experiment(X, Y, dname, onames[0], modes=modes, seed=seed)

    print(f"\n{'='*62}")
    print("  All experiments completed.")
    print(f"  Plots saved in: {OUT_DIR}/")
    print("=" * 62)


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="forward_once_regression_multiple",
        description="Train Forward-Once and/or Adam regressors per dataset.")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
                         "its own split (default: 1 = only the base seed)")
    ap.add_argument("--modes", type=str, default=",".join(MODES),
                    help=f"comma-separated modes to train: {', '.join(VALID_MODES)} "
                         f"(default: {','.join(MODES)})")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())