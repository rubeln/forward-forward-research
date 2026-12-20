"""
Forward-Once vs. Adam – Regression Benchmark (Datensätze 1–9)
==============================================================
 1. Diabetes            (sklearn)   10 Features  1 Ausgabe
 2. Energy Efficiency   (UCI)        8 Features  2 Ausgaben -> 2 separate Netze
 3. Superconductivity   (UCI)       81 Features  1 Ausgabe
 4. Concrete            (UCI)        8 Features  1 Ausgabe
 5. Airfoil             (UCI)        5 Features  1 Ausgabe
 6. Wine Quality        (UCI)       11 Features  1 Ausgabe
 7. Bike Sharing        (UCI)       12 Features  1 Ausgabe
 8. Auto MPG            (UCI)        7 Features  1 Ausgabe
 9. Appliances Energy   (UCI/ucimlrepo) 27 Features  1 Ausgabe

Architektur (gleich fuer Forward-Once und Adam):
    input -> 64 -> 32 -> 16 -> 1  (ReLU versteckt, linearer Ausgang)

Forward-Once: exakt dieselbe Goodness-Lernregel wie in forward_once_california.py;
              LR_FO / LR_OUT pro Datensatz optimiert (Grid-Search, 200 Ep).
Adam:         Standard-Backpropagation mit Adam-Optimierer (lr=1e-3)

Plots:  results_plots/<Datensatz>_<Ausgabe>_mse.png
        (Forward-Once Train/Test vs. Adam Train/Test ueber 200 Episoden)

Abhaengigkeiten:
    pip install numpy scikit-learn matplotlib pandas openpyxl xlrd
"""

import argparse, io, os, zipfile, urllib.request, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from legacy.prior_research.fo_basic_optimized.perf_tracker import PerfRun, count_flops, peak_bytes

# ─── Seed & Hyperparameter ──────────────────────────────────────────────────

SEED      = 42
np.random.seed(SEED)

HIDDEN    = [64, 32, 16]   # Versteckte Schichten (identisch fuer FO & Adam)
MAX_EP    = 200
SPLIT     = 0.20

# Anzahl der genutzten Trainingszeilen nach dem Train/Test-Split (None = alle nutzen).
# Der Testsplit bleibt davon unberuehrt -- nur die Trainingsmenge wird auf die ersten
# N_TRAIN_ROWS Zeilen (nach dem zufaelligen Split) begrenzt. Nuetzlich, um mit
# ff_playground's stark eingeschraenkten num_labeled_samples (z.B. 100) fair zu vergleichen.
N_TRAIN_ROWS = None

# Forward-Once – default (fallback), optimiert pro Datensatz unten
LR_FO_DEF = 0.8e-3
LR_OUT_DEF = 0.8e-2
GRAD_CLIP = 1.0

# Optimierte LR_FO / LR_OUT pro Datensatz (per v2 Grid-Search, 50 Ep Suchen)
DATASET_LR = {
    "California_Housing":  (3.0e-3, 1.5e-2),
    "Diabetes":            (1.5e-3, 3.0e-2),
    "Energy_Efficiency":   (4.0e-3, 2.0e-2),
    "Superconductivity":   (1.0e-4, 3.0e-2),
    "Concrete":            (4.0e-3, 1.5e-2),
    "Airfoil":             (1.5e-3, 2.5e-2),
    "Wine_Quality":        (1.5e-3, 4.0e-2),
    "Bike_Sharing":        (3.5e-3, 2.0e-2),
    "Auto_MPG":            (5.0e-3, 4.0e-2),
}

# Adam
ADAM_LR   = 1e-3
B1, B2    = 0.9, 0.999
EPS_ADAM  = 1e-8

OUT_DIR   = "results_plots"
MODELS_DIR = "trained_models"  # Directory to save trained models
PROJECT   = "fo_basic_optimized"

VALID_MODES = ("forward_once", "adam")
MODES = list(VALID_MODES)  # default: train both; override via --modes


# ─── Hilfsfunktionen ────────────────────────────────────────────────────────

def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-8)

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)

def bias_norm(h: np.ndarray) -> np.ndarray:
    """Haengt Bias-Neuron (Wert 1) an und normiert per L2."""
    return l2_norm(np.append(h, 1.0))


# ─── Forward-Once Regressor ─────────────────────────────────────────────────

class ForwardOnceRegressor:
    """
    Exakt dieselbe Lernregel wie im California-Housing-Beispiel, parametrisiert
    ueber in_size:

      Architektur:  in_size -> 64 -> 32 -> 16 -> 1  (lineares Ausgangs-Neuron)

      Jede versteckte Schicht l:
        Bias-Neuron anhaengen + L2-normieren -> Goodness-Update proportional zum Fehler e:
          W[l] -= lr_fo * e * 2 * outer(h_in_norm, h * relu'(z))

      Ausgangs-Neuron (linear, Delta-Lernregel):
          y_pred  = w_out . h_last_norm + b_out
          w_out  -= lr_out * clip(e) * h_last_norm
          b_out  -= lr_out * clip(e)
    """

    def __init__(self, in_size: int):
        rng = np.random.default_rng(SEED)
        self.sizes = [in_size] + HIDDEN        # z.B. [10, 64, 32, 16]
        self.nh    = len(self.sizes) - 1
        self.W: list = []
        for l in range(self.nh):
            fi = self.sizes[l] + 1             # +1 fuer integriertes Bias-Neuron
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

    def train_sample(self, x: np.ndarray, y_true: float,
                     lr_fo=None, lr_out=None, grad_clip=None):
        if lr_fo is None: lr_fo = LR_FO_DEF
        if lr_out is None: lr_out = LR_OUT_DEF
        if grad_clip is None: grad_clip = GRAD_CLIP
        y_pred, acts, zs, h_ins = self._forward(x)
        e = y_pred - float(y_true)
        for l in range(self.nh):
            rmask = (zs[l] > 0.0).astype(np.float64)
            d     = e * 2.0 * acts[l] * rmask
            dn    = np.linalg.norm(d)
            if dn > grad_clip:
                d *= grad_clip / dn
            self.W[l] -= lr_fo * np.outer(h_ins[l], d)
        ec = np.clip(e, -grad_clip, grad_clip)
        self.w_out -= lr_out * ec * h_ins[-1]
        self.b_out -= lr_out * ec


# ─── Adam Backprop Regressor ─────────────────────────────────────────────────

class AdamRegressor:
    """
    Standard-Backpropagation mit Adam-Optimierer.
    Selbe Architektur wie ForwardOnceRegressor:
      in_size -> 64 -> 32 -> 16 -> 1  (ReLU versteckt, linearer Ausgang)
    Keine L2-Normierung, kein Bias-als-Neuron – klassische b-Vektoren.
    Online-Training (1 Sample pro Update), t zaehlt ueber alle Schritte.
    """

    def __init__(self, in_size: int):
        rng = np.random.default_rng(SEED)
        self.sizes = [in_size] + HIDDEN + [1]  # z.B. [10, 64, 32, 16, 1]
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
            h = relu(z) if l < self.nl - 1 else z   # letzter Layer: linear
            acts.append(h.copy())
        return float(acts[-1][0]), acts, zs

    def predict(self, x: np.ndarray) -> float:
        return self._forward(x)[0]

    def train_sample(self, x: np.ndarray, y_true: float,
                     lr_adam=None, b1_=None, b2_=None):
        if lr_adam is None: lr_adam = ADAM_LR
        if b1_ is None: b1_ = B1
        if b2_ is None: b2_ = B2
        y_pred, acts, zs = self._forward(x)
        self.t += 1
        # dL/d_output = (y_pred - y_true)  fuer L = 0.5*(y_pred-y_true)^2
        delta = np.array([y_pred - float(y_true)])

        for l in reversed(range(self.nl)):
            dW = np.outer(acts[l], delta)    # Gradient W[l]
            db = delta.copy()                # Gradient b[l]
            if l > 0:
                # Gradient in Richtung Eingang: durch ReLU des vorherigen Layers
                delta  = delta @ self.W[l].T
                delta *= (zs[l - 1] > 0).astype(np.float64)   # ReLU'

            # Adam-Momentschaetzungen
            t = self.t
            self.mW[l] = b1_ * self.mW[l] + (1 - b1_) * dW
            self.vW[l] = b2_ * self.vW[l] + (1 - b2_) * dW ** 2
            self.mb[l] = b1_ * self.mb[l] + (1 - b1_) * db
            self.vb[l] = b2_ * self.vb[l] + (1 - b2_) * db ** 2
            # Bias-Korrektur
            mWh = self.mW[l] / (1.0 - b1_ ** t)
            vWh = self.vW[l] / (1.0 - b2_ ** t)
            mbh = self.mb[l] / (1.0 - b1_ ** t)
            vbh = self.vb[l] / (1.0 - b2_ ** t)
            # Parameterupdate
            self.W[l] -= lr_adam * mWh / (np.sqrt(vWh) + EPS_ADAM)
            self.b[l] -= lr_adam * mbh / (np.sqrt(vbh) + EPS_ADAM)


# ─── Synthetischer Fallback ──────────────────────────────────────────────────

def _synth(n: int, p: int, q: int = 1, noise: float = 0.3):
    """Lineare Regression mit Gauss-Rauschen als synthetischer Fallback."""
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((n, p))
    W = rng.standard_normal((p, q))
    Y = X @ W + rng.standard_normal((n, q)) * noise
    return X, Y.ravel() if q == 1 else Y


# ─── Datensatz-Loader ────────────────────────────────────────────────────────

def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def load_california_housing():
    """8 Features | Ziel: Medianhaeuserpreise (MedHouseVal, in $100,000s)"""
    try:
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        print("  California Housing: geladen via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        print(f"  California Housing: Fallback synthetisch ({e})")
        return _synth(20640, 8)


def load_diabetes():
    """10 Features | Ziel: Krankheitsverlauf (skaliert)"""
    try:
        from sklearn.datasets import load_diabetes as _ld
        d = _ld()
        print("  Diabetes: geladen via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        print(f"  Diabetes: Fallback synthetisch ({e})")
        return _synth(442, 10)


def load_energy_efficiency():
    """8 Features | Ziele: Heating Load (Y1), Cooling Load (Y2)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00242/ENB2012_data.xlsx")
    try:
        import pandas as pd
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="openpyxl")
        X  = df.iloc[:, :8].values.astype(np.float64)
        Y  = df.iloc[:, 8:10].values.astype(np.float64)
        print("  Energy Efficiency: geladen via UCI")
        return X, Y
    except Exception as e:
        print(f"  Energy Efficiency: Fallback synthetisch ({e})")
        return _synth(768, 8, q=2)


def load_superconductivity():
    """81 Features | Ziel: Kritische Temperatur"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00464/superconduct.zip")
    try:
        import pandas as pd
        zf = zipfile.ZipFile(io.BytesIO(_fetch(url)))
        with zf.open("train.csv") as f:
            df = pd.read_csv(f)
        X = df.iloc[:, :-1].values.astype(np.float64)
        y = df.iloc[:, -1].values.astype(np.float64)
        print("  Superconductivity: geladen via UCI")
        return X, y
    except Exception as e:
        print(f"  Superconductivity: Fallback synthetisch ({e})")
        return _synth(5000, 81)   # reduzierte Groesse fuer Geschwindigkeit


def load_concrete():
    """8 Features | Ziel: Druckfestigkeit (MPa)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/concrete/compressive/Concrete_Data.xls")
    try:
        import pandas as pd
        df = pd.read_excel(io.BytesIO(_fetch(url)), engine="xlrd")
        X  = df.iloc[:, :8].values.astype(np.float64)
        y  = df.iloc[:, 8].values.astype(np.float64)
        print("  Concrete: geladen via UCI")
        return X, y
    except Exception as e:
        print(f"  Concrete: Fallback synthetisch ({e})")
        return _synth(1030, 8)


def load_airfoil():
    """5 Features | Ziel: Schalldruckpegel (dB)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/00291/airfoil_self_noise.dat")
    try:
        import pandas as pd
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep="\t", header=None)
        X  = df.iloc[:, :5].values.astype(np.float64)
        y  = df.iloc[:, 5].values.astype(np.float64)
        print("  Airfoil: geladen via UCI")
        return X, y
    except Exception as e:
        print(f"  Airfoil: Fallback synthetisch ({e})")
        return _synth(1503, 5)


def load_wine_quality():
    """11 Features | Ziel: Weinqualitaet (0–10)"""
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases"
           "/wine-quality/winequality-red.csv")
    try:
        import pandas as pd
        df = pd.read_csv(io.BytesIO(_fetch(url)), sep=";")
        X  = df.iloc[:, :11].values.astype(np.float64)
        y  = df.iloc[:, 11].values.astype(np.float64)
        print("  Wine Quality: geladen via UCI")
        return X, y
    except Exception as e:
        print(f"  Wine Quality: Fallback synthetisch ({e})")
        return _synth(1599, 11)


def load_bike_sharing():
    """12 Features | Ziel: Anzahl Fahrradverleihungen (cnt)"""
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
        print("  Bike Sharing: geladen via UCI")
        return X, y
    except Exception as e:
        print(f"  Bike Sharing: Fallback synthetisch ({e})")
        return _synth(17379, 12)


def load_auto_mpg():
    """7 Features | Ziel: Kraftstoffverbrauch (mpg)"""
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
        print("  Auto MPG: geladen via UCI")
        return X, y
    except Exception as e:
        print(f"  Auto MPG: Fallback synthetisch ({e})")
        return _synth(392, 7)


def load_appliances_energy():
    """27 Features | Ziel: Appliances (Energieverbrauch in Wh)"""
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=374)
        X = dataset.data.features.drop(columns=["date"], errors="ignore").values.astype(np.float64)
        y = dataset.data.targets.values.astype(np.float64).ravel()
        print("  Appliances Energy: geladen via ucimlrepo")
        return X, y
    except Exception as e:
        print(f"  Appliances Energy: Fallback synthetisch ({e})")
        return _synth(19735, 27)


# ─── Training & Plotting ─────────────────────────────────────────────────────

def run_experiment(X: np.ndarray, y: np.ndarray,
                   dname: str, oname: str,
                   lr_fo=None, lr_out=None, n_train=None, modes=MODES):
    """
    Trainiert die in `modes` gewaehlten Modelle ("forward_once", "adam", oder beide)
    je MAX_EP Episoden auf einem Datensatz und speichert einen Vergleichs-PNG-Plot.

    lr_fo / lr_out: pro-Datensatz optimierte LR (None = Default).
    n_train: Anzahl der Trainingszeilen nach dem Split (None = alle nutzen). Der
             Testsplit bleibt in jedem Fall unveraendert.
    """
    unknown = set(modes) - set(VALID_MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {VALID_MODES}")
    rng    = np.random.default_rng(SEED)
    idx    = rng.permutation(len(X))
    n_test = int(len(X) * SPLIT)
    X_te, y_te = X[idx[:n_test]],  y[idx[:n_test]]
    X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]

    if n_train is not None:
        X_tr, y_tr = X_tr[:n_train], y_tr[:n_train]

    sc   = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    ym   = y_tr.mean()
    ys   = y_tr.std() + 1e-8
    y_trs = (y_tr - ym) / ys
    y_tes = (y_te - ym) / ys

    in_sz = X_tr.shape[1]
    tag   = f"{dname}/{oname}"
    arch  = f"{in_sz}→" + "→".join(str(h) for h in HIDDEN) + "→1"

    print(f"\n  Architektur : {arch}  |  n_train={len(X_tr)}  n_test={len(X_te)}")

    fo_tr_hist, fo_te_hist = [], []
    ad_tr_hist, ad_te_hist = [], []
    fo = ad = None
    probes = {}   # mode -> (PerfRun, step_fn, infer_fn, step_cost, infer_cost)

    def start_perf(mode, model, step):
        """FLOPs/Speicher: eine Einheit (1 Update, 1 Inferenz) auf Kopien messen, dann hochrechnen."""
        infer = lambda m, a: m.predict(a)                                     # noqa: E731
        probes[mode] = (PerfRun(PROJECT, dname, oname, mode, arch,
                                data=(X_tr, y_trs, X_te, y_tes)),
                        step, infer,
                        count_flops(step, model, X_tr[0], y_trs[0]),
                        count_flops(infer, model, X_tr[0]))

    def track(mode):
        perf, _, _, step_cost, infer_cost = probes[mode]
        perf.add("train", step_cost, len(X_tr))
        perf.add("eval", infer_cost, len(X_tr) + len(X_te))

    # ── Forward-Once ──────────────────────────────────────────────────────
    if "forward_once" in modes:
        fo     = ForwardOnceRegressor(in_sz)
        rng_fo = np.random.default_rng(SEED + 1)

        print(f"\n  [Forward-Once] {tag}")
        start_perf("forward_once", fo,
                   lambda m, a, b: m.train_sample(a, b, lr_fo=lr_fo, lr_out=lr_out))
        for ep in range(1, MAX_EP + 1):
            perm = rng_fo.permutation(len(X_tr))
            for i in perm:
                fo.train_sample(X_tr[i], y_trs[i], lr_fo=lr_fo, lr_out=lr_out)
            pt = np.array([fo.predict(x) for x in X_tr])
            pv = np.array([fo.predict(x) for x in X_te])
            track("forward_once")
            probes["forward_once"][0].end_epoch(ep)
            fo_tr_hist.append(float(np.mean((pt - y_trs) ** 2)))
            fo_te_hist.append(float(np.mean((pv - y_tes) ** 2)))
            if ep == 1 or ep % 50 == 0:
                print(f"    ep {ep:>3d}/{MAX_EP}  |  Train={fo_tr_hist[-1]:.4f}"
                      f"  Test={fo_te_hist[-1]:.4f}")

    # ── Adam ──────────────────────────────────────────────────────────────
    if "adam" in modes:
        ad      = AdamRegressor(in_sz)
        rng_ad  = np.random.default_rng(SEED + 1)   # gleiche Reihenfolge wie FO

        print(f"\n  [Adam] {tag}")
        start_perf("adam", ad, lambda m, a, b: m.train_sample(a, b))
        for ep in range(1, MAX_EP + 1):
            perm = rng_ad.permutation(len(X_tr))
            for i in perm:
                ad.train_sample(X_tr[i], y_trs[i])
            pt = np.array([ad.predict(x) for x in X_tr])
            pv = np.array([ad.predict(x) for x in X_te])
            track("adam")
            probes["adam"][0].end_epoch(ep)
            ad_tr_hist.append(float(np.mean((pt - y_trs) ** 2)))
            ad_te_hist.append(float(np.mean((pv - y_tes) ** 2)))
            if ep == 1 or ep % 50 == 0:
                print(f"    ep {ep:>3d}/{MAX_EP}  |  Train={ad_tr_hist[-1]:.4f}"
                      f"  Test={ad_te_hist[-1]:.4f}")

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
    ax.set_title(f"MSE over{MAX_EP} Episoden  |  Architektur: {arch}",
                 fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.text(0.02, 0.97, "\n".join(info_lines), transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9))

    plt.tight_layout()
    safe_oname = oname.replace(" ", "_")
    fname = os.path.join(OUT_DIR, f"{dname}_{safe_oname}_mse.png")
    fig.savefig(fname, dpi=150)
    fig.savefig(fname.replace('.png', '.pdf'))
    plt.close()
    print(f"\n  -> Plot gespeichert: {fname}")

    # Save the trained model(s). This unconditionally overwrites any previously saved
    # model at the path with the just-trained (final-epoch) model -- there is no
    # "keep the best" comparison; the newest training run always wins.
    os.makedirs(MODELS_DIR, exist_ok=True)
    for mode, model in (("forward_once", fo), ("adam", ad)):
        if mode not in modes:
            continue
        model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_{mode}.pkl")
        if os.path.exists(model_path):
            print(f"  -> Ueberschreibe vorhandenes Modell: {model_path}")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"  -> {mode} Modell gespeichert: {model_path}")

        perf, step, infer, _, infer_cost = probes[mode]
        perf.finish(model, inference=infer_cost,
                    peak={"train_step": peak_bytes(step, model, X_tr[0], y_trs[0]),
                          "inference": peak_bytes(infer, model, X_tr[0])},
                    extra={"epochs_run": MAX_EP, "n_updates": MAX_EP * len(X_tr), "batch_size": 1})


# ─── Hauptprogramm ───────────────────────────────────────────────────────────

def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",")]
    unknown = set(modes) - set(VALID_MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {VALID_MODES}")

    # (Datensatzname, Loader-Funktion, [Ausgabe-Labels])
    # Bei mehrdimensionalen Ausgaben: ein separates Experiment pro Label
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
    ]
        

    print("=" * 62)
    print("  Forward-Once vs. Adam – Regression Benchmark")
    print(f"  Architektur : input -> {' -> '.join(str(h) for h in HIDDEN)} -> 1")
    print(f"  Episodes    : {MAX_EP}   |   Test-Anteil : {SPLIT*100:.0f} %")
    print(f"  Modi        : {modes}")
    if "forward_once" in modes:
        print(f"  FO  lr_fo={LR_FO_DEF}  lr_out={LR_OUT_DEF}  (pro-Datensatz optimiert)")
    if "adam" in modes:
        print(f"  Adam lr={ADAM_LR}  b1={B1}  b2={B2}")
    print(f"  Ausgabe     : {OUT_DIR}/")
    print("=" * 62)

    for dname, loader, onames in DATASETS:
        # Pro-Datensatz optimierte LR nachschlagen
        lr_fo_opt, lr_out_opt = DATASET_LR.get(dname, (LR_FO_DEF, LR_OUT_DEF))
        print(f"\n{'='*62}")
        print(f"  Datensatz: {dname}  (Ausgaben: {onames})")
        if "forward_once" in modes:
            print(f"  FO  lr_fo={lr_fo_opt:.1e}  lr_out={lr_out_opt:.1e}")
        print(f"{'='*62}")
        X, Y = loader()
        # Mehrdimensionale Ausgabe: ein Netz pro Ausgabe
        if isinstance(Y, np.ndarray) and Y.ndim == 2:
            for oi, oname in enumerate(onames):
                run_experiment(X, Y[:, oi], dname, oname,
                               lr_fo=lr_fo_opt, lr_out=lr_out_opt, n_train=N_TRAIN_ROWS,
                               modes=modes)
        else:
            run_experiment(X, Y, dname, onames[0],
                           lr_fo=lr_fo_opt, lr_out=lr_out_opt, n_train=N_TRAIN_ROWS, modes=modes)

    print(f"\n{'='*62}")
    print("  Alle Experimente abgeschlossen.")
    print(f"  Plots gespeichert in: {OUT_DIR}/")
    print("=" * 62)


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="forward_once_regression_multiple_optimized_LR",
        description="Train Forward-Once (per-dataset optimised LR) and/or Adam regressors per dataset.")
    ap.add_argument("--modes", type=str, default=",".join(MODES),
                    help=f"comma-separated modes to train: {', '.join(VALID_MODES)} "
                         f"(default: {','.join(MODES)})")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())