"""
Forward-Once vs. Adam – Regression Benchmark (Datensätze 3–10)
==============================================================
 3. Diabetes            (sklearn)   10 Features  1 Ausgabe
 4. Energy Efficiency   (UCI)        8 Features  2 Ausgaben -> 2 separate Netze
 5. Superconductivity   (UCI)       81 Features  1 Ausgabe
 6. Concrete            (UCI)        8 Features  1 Ausgabe
 7. Airfoil             (UCI)        5 Features  1 Ausgabe
 8. Wine Quality        (UCI)       11 Features  1 Ausgabe
 9. Bike Sharing        (UCI)       12 Features  1 Ausgabe
10. Auto MPG            (UCI)        7 Features  1 Ausgabe

Architektur (gleich fuer Forward-Once und Adam):
    input -> 64 -> 32 -> 16, je Schicht ein linearer Kopf (ReLU versteckt)

Forward-Once: Progressive Residual Regression (Predictive Coding) mit Input Skip
              Connections -- siehe ../.prompts/progr_residual_regression.md. Statt
              eines globalen Fehlers und einer einzigen Ausgabe am Ende bekommt jede
              versteckte Schicht einen eigenen lokalen Vorhersage-Kopf und lernt, das
              Residuum zu erklaeren, das die vorherige Schicht uebrig gelassen hat;
              tiefere Schichten sehen zusaetzlich per Skip Connection die rohen
              Eingabefeatures x (siehe ForwardOnceRegressor unten).
Adam:         Dieselbe Struktur (Input Skip Connections, lokaler Kopf je Schicht,
              progressive Residuen, Endvorhersage = Summe der Kopf-Vorhersagen),
              aber mit echtem Backprop (kein Stop-Gradient) und Adam (lr=1e-3)
              trainiert -- siehe AdamRegressor unten.

Plots:  results_plots/<Datensatz>_<Ausgabe>_mse.png
        (Forward-Once Train/Test vs. Adam Train/Test ueber 200 Episoden)

Abhaengigkeiten:
    pip install numpy scikit-learn matplotlib pandas openpyxl xlrd
"""

import argparse, copy, io, os, pickle, zipfile, urllib.request
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from perf_tracker import PerfRun, count_flops, peak_bytes

# ─── Seed & Hyperparameter ──────────────────────────────────────────────────

SEED      = 42
np.random.seed(SEED)

HIDDEN    = [64, 32, 16]   # Versteckte Schichten (identisch fuer FO & Adam)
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
PROJECT   = "fo_progressive_residual_regression"

VALID_MODES = ("forward_once", "adam")
MODES = ["forward_once", "adam"]  # default; e.g. --modes adam or --modes forward_once,adam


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
    Progressive Residual Regression (Predictive Coding) with Input Skip Connections
    (see ../.prompts/progr_residual_regression.md), parametrisiert ueber in_size:

      Architektur:  in_size -> 64 -> 32 -> 16  (jede Schicht besitzt einen eigenen
      lokalen linearen Vorhersage-Kopf; es gibt keine gemeinsame Ausgangsschicht --
      die Endvorhersage ist die Summe aller lokalen Vorhersagen).

      Input Skip Connections: x_norm = bias_norm(x) wird einmal berechnet und bei
      jeder Schicht l > 0 zusaetzlich zur vorherigen Aktivierung mit eingespeist:
          h_in^(0)   = x_norm
          h_in^(l>0) = bias_norm(concat[h_acts^(l-1), x_norm]))
      So behalten auch tiefe Schichten direkten Zugriff auf die rohen Eingabe-
      features, statt nur auf das, was die vorherige Schicht durchgelassen hat.

      Progressive Residuen: statt eines global geteilten Fehlers bekommt jede
      Schicht ihr eigenes Zielresiduum -- was die vorherigen Schichten schon erklaert
      haben, wird abgezogen, bevor die naechste Schicht dran ist:
          y_target^(0)   = y_true
          y_target^(l>0) = y_target^(l-1) - yhat_(l-1)
          e_l = yhat_l - y_target^(l)
      Die Endvorhersage ist die Summe aller lokalen Vorhersagen: yhat = sum_l yhat_l.

      Update pro Schicht l (rein lokal, kein Backprop durch die Schichten):
        Repraesentation W[l]:
          d_l = e_l * 2 * h_acts^(l) * relu'(z^(l))   (clip auf GRAD_CLIP)
          W[l] -= LR_FO * outer(h_in^(l), d_l)
        Lokaler Ausgangs-Kopf (linear, Delta-Lernregel):
          yhat_l = w_out_list[l] . bias_norm(h_acts^(l)) + b_out_list[l]
          w_out_list[l] -= LR_OUT * clip(e_l) * bias_norm(h_acts^(l))
          b_out_list[l] -= LR_OUT * clip(e_l)
    """

    def __init__(self, in_size: int):
        rng = np.random.default_rng(SEED)
        self.in_size = in_size # number of input features
        self.sizes = [in_size] + HIDDEN        # z.B. [8, 64, 32, 16]
        self.nh    = len(self.sizes) - 1 # number of hidden layers
        self.W: list = []
        self.w_out_list: list = []
        self.b_out_list: list = []
        for l in range(self.nh):
            if l == 0:
                fi = in_size + 1                        # x_norm = bias_norm(x)
            else:
                fi = self.sizes[l] + in_size + 2         # bias_norm(concat[h_acts^(l-1), x_norm])
            fo = self.sizes[l + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            out_in = fo + 1                              # + bias-as-neuron fuer den Kopf
            self.w_out_list.append(rng.standard_normal(out_in) * np.sqrt(2.0 / out_in))
            self.b_out_list.append(0.0)

    def _forward(self, x: np.ndarray):
        x_norm = bias_norm(x)   # skip-connection source, reused at every layer l > 0
        h_ins, acts, zs, h_out_norms, y_locals = [], [], [], [], []
        for l in range(self.nh):
            h_in = x_norm if l == 0 else bias_norm(np.concatenate([acts[l - 1], x_norm]))
            z = h_in @ self.W[l]
            h = relu(z)
            h_out_norm = bias_norm(h)
            y_l = float(np.dot(self.w_out_list[l], h_out_norm) + self.b_out_list[l])

            h_ins.append(h_in)
            zs.append(z)
            acts.append(h.copy())
            h_out_norms.append(h_out_norm)
            y_locals.append(y_l)
        y_pred = float(np.sum(y_locals))
        return y_pred, acts, zs, h_ins, h_out_norms, y_locals

    def predict(self, x: np.ndarray) -> float:
        return self._forward(x)[0]

    def train_sample(self, x: np.ndarray, y_true: float):
        _, acts, zs, h_ins, h_out_norms, y_locals = self._forward(x)
        y_target = float(y_true)
        for l in range(self.nh): # for l in range of number of hidden layers
            e = y_locals[l] - y_target

            rmask = (zs[l] > 0.0).astype(np.float64) # ReLU derivative
            d     = e * 2.0 * acts[l] * rmask
            dn    = np.linalg.norm(d)
            if dn > GRAD_CLIP:
                d *= GRAD_CLIP / dn
            self.W[l] -= LR_FO * np.outer(h_ins[l], d)

            # Local head update
            ec = np.clip(e, -GRAD_CLIP, GRAD_CLIP) # Außreisserwerte ausschließen
            self.w_out_list[l] -= LR_OUT * ec * h_out_norms[l]
            self.b_out_list[l] -= LR_OUT * ec

            y_target -= y_locals[l]   # remaining residual for the next layer


# ─── Adam Backprop Regressor ─────────────────────────────────────────────────

class AdamRegressor:
    """
    Backprop/Adam-Gegenstueck zum ForwardOnceRegressor: gleiche Struktur, aber die
    Gewichte werden mit echtem Backprop und Adam trainiert statt mit lokalen Regeln.

      Architektur:  in_size -> 64 -> 32 -> 16, jede Schicht mit eigenem linearen
      Vorhersage-Kopf; die Endvorhersage ist die Summe aller Kopf-Vorhersagen.

      Input Skip Connections (roh, ohne L2-Normierung; klassische Bias-Vektoren):
          u_0       = x
          u_(l>0)   = concat[h_(l-1), x]
          z_l = u_l W_l + b_l,   h_l = relu(z_l),   yhat_l = h_l . wh_l + bh_l

      Progressive Residuen: Schicht l erklaert, was die Schichten davor uebrig
      gelassen haben:
          t_l = y - sum_(k<l) yhat_k,     e_l = yhat_l - t_l = sum_(k<=l) yhat_k - y
          L   = sum_l 0.5 * e_l^2
      (jeder Praefix der Kaskade wird supervidiert, auch die Zwischenergebnisse).

      Unterschied zum Forward-Once-Modell: kein Stop-Gradient. Der Gradient von L
      fliesst durch alle Schichten zurueck (auch durch die Skip-Pfade in W_(l+1) und
      durch die Residualziele t_l), und alle Parameter werden gemeinsam mit Adam
      aktualisiert. Online-Training (1 Sample pro Update), t zaehlt ueber alle Schritte.
    """

    def __init__(self, in_size: int):
        rng = np.random.default_rng(SEED)
        self.in_size = in_size
        self.sizes = [in_size] + HIDDEN
        self.nh    = len(self.sizes) - 1
        self.W, self.b, self.wh, self.bh = [], [], [], []
        for l in range(self.nh):
            fi = in_size if l == 0 else self.sizes[l] + in_size   # concat[h_(l-1), x]
            fo = self.sizes[l + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            self.b.append(np.zeros(fo))
            self.wh.append(rng.standard_normal(fo) * np.sqrt(1.0 / fo))
            self.bh.append(np.zeros(1))
        self._groups = (self.W, self.b, self.wh, self.bh)
        self.opt_m = [[np.zeros_like(p) for p in g] for g in self._groups]
        self.opt_v = [[np.zeros_like(p) for p in g] for g in self._groups]
        self.t = 0

    def _forward(self, x: np.ndarray):
        us, zs, acts, y_locals = [], [], [], []
        for l in range(self.nh):
            u = x if l == 0 else np.concatenate([acts[l - 1], x])   # skip connection
            z = u @ self.W[l] + self.b[l]
            h = relu(z)
            us.append(u)
            zs.append(z)
            acts.append(h)
            y_locals.append(float(h @ self.wh[l]) + float(self.bh[l][0]))
        return float(np.sum(y_locals)), us, zs, acts, y_locals

    def predict(self, x: np.ndarray) -> float:
        return self._forward(x)[0]

    def train_sample(self, x: np.ndarray, y_true: float):
        _, us, zs, acts, y_locals = self._forward(x)
        self.t += 1

        e = np.cumsum(y_locals) - float(y_true)    # e_l: Fehler nach den Schichten 0..l
        g = np.cumsum(e[::-1])[::-1]               # dL/d(yhat_k) = sum_(l>=k) e_l

        # Erst alle Gradienten bestimmen (mit den alten Gewichten), dann updaten.
        grads = [[None] * self.nh for _ in self._groups]
        dz_next = None
        for l in reversed(range(self.nh)):
            dh = g[l] * self.wh[l]                                   # ueber den lokalen Kopf
            if dz_next is not None:                                  # ueber den Pfad zur naechsten Schicht
                dh = dh + self.W[l + 1][:self.sizes[l + 1]] @ dz_next
            dz = dh * (zs[l] > 0.0)                                  # ReLU'
            grads[0][l] = np.outer(us[l], dz)
            grads[1][l] = dz
            grads[2][l] = g[l] * acts[l]
            grads[3][l] = np.array([g[l]])
            dz_next = dz

        t = self.t
        for gi, group in enumerate(self._groups):
            for l, param in enumerate(group):
                grad = grads[gi][l]
                m = self.opt_m[gi][l] = B1 * self.opt_m[gi][l] + (1 - B1) * grad
                v = self.opt_v[gi][l] = B2 * self.opt_v[gi][l] + (1 - B2) * grad ** 2
                param -= ADAM_LR * (m / (1.0 - B1 ** t)) / (np.sqrt(v / (1.0 - B2 ** t)) + EPS_ADAM)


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


# ─── Performance-Tracking (FLOPs & Speicher) ─────────────────────────────────

def _probe(model, x: np.ndarray, y: float) -> dict:
    """Misst FLOPs/Peak-Speicher je Update (1 Sample) und je Inferenz (1 Sample) auf Kopien."""
    step  = lambda m, a, b: m.train_sample(a, b)   # noqa: E731
    infer = lambda m, a: m.predict(a)              # noqa: E731
    return {"step": count_flops(step, model, x, y),
            "infer": count_flops(infer, model, x),
            "peak": {"train_step": peak_bytes(step, model, x, y),
                     "inference": peak_bytes(infer, model, x)}}


# ─── Training & Plotting ─────────────────────────────────────────────────────

def run_experiment(X: np.ndarray, y: np.ndarray,
                   dname: str, oname: str, modes=MODES):
    """
    Trainiert die in `modes` gewaehlten Modelle ("forward_once", "adam", oder beide)
    je MAX_EP Episoden auf einem Datensatz und speichert einen Vergleichs-PNG-Plot.
    """
    unknown = set(modes) - set(VALID_MODES)
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; choices: {VALID_MODES}")
    rng    = np.random.default_rng(SEED)
    idx    = rng.permutation(len(X))
    n_test = int(len(X) * SPLIT)
    X_te, y_te = X[idx[:n_test]],  y[idx[:n_test]]
    X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]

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
    best_fo_test_mse, best_fo_epoch, best_fo_state = float("inf"), 0, None
    best_ad_test_mse, best_ad_epoch, best_ad_state = float("inf"), 0, None

    # ── Forward-Once ──────────────────────────────────────────────────────
    if "forward_once" in modes:
        fo     = ForwardOnceRegressor(in_sz)
        rng_fo = np.random.default_rng(SEED + 1)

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
        perf_fo.finish(best_fo_state, inference=probe_fo["infer"],
                        peak=probe_fo["peak"],
                        extra={"epochs_run": MAX_EP, "best_epoch": best_fo_epoch,
                               "n_updates": MAX_EP * len(X_tr), "batch_size": 1})

    # ── Adam ──────────────────────────────────────────────────────────────
    if "adam" in modes:
        ad      = AdamRegressor(in_sz)
        rng_ad  = np.random.default_rng(SEED + 1)   # gleiche Reihenfolge wie FO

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
    ax.set_ylabel("MSE  (standardisierte Zielwerte)", fontsize=11)
    ax.set_title(f"MSE ueber {MAX_EP} Episoden  |  Architektur: {arch}",
                 fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.text(0.02, 0.97, "\n".join(info_lines), transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9))

    plt.tight_layout()
    safe_oname = oname.replace(" ", "_")
    fname = os.path.join(OUT_DIR, f"{dname}_{safe_oname}_mse.png")
    fig.savefig(fname, dpi=150)
    plt.close()
    print(f"\n  -> Plot gespeichert: {fname}")

    # ── Save best (lowest test-MSE) checkpoints for the trained mode(s) ──
    os.makedirs(MODELS_DIR, exist_ok=True)
    if "forward_once" in modes:
        fo_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_forward_forward.pkl")
        with open(fo_path, "wb") as f:
            pickle.dump(best_fo_state, f)
        print(f"  -> Forward-Once Modell gespeichert: {fo_path}")

    if "adam" in modes:
        ad_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_adam.pkl")
        with open(ad_path, "wb") as f:
            pickle.dump(best_ad_state, f)
        print(f"  -> Adam Modell gespeichert: {ad_path}")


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
        ("Diabetes",          load_diabetes,          ["Progress"]),
        ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
        ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
        ("Concrete",          load_concrete,          ["Compressive_Strength"]),
        ("Airfoil",           load_airfoil,           ["Sound_Pressure"]),
        ("Wine_Quality",      load_wine_quality,      ["Quality"]),
        ("Bike_Sharing",      load_bike_sharing,      ["Count"]),
        ("Auto_MPG",          load_auto_mpg,          ["MPG"]),
        ("California_Housing", load_california_housing, ["MedHouseVal"])
    ]

    print("=" * 62)
    print("  Forward-Once vs. Adam – Regression Benchmark")
    print(f"  Architektur : input -> {' -> '.join(str(h) for h in HIDDEN)} -> 1")
    print(f"  Episoden    : {MAX_EP}   |   Test-Anteil : {SPLIT*100:.0f} %")
    print(f"  Modi        : {modes}")
    if "forward_once" in modes:
        print(f"  FO  lr_fo={LR_FO}  lr_out={LR_OUT}")
    if "adam" in modes:
        print(f"  Adam lr={ADAM_LR}  b1={B1}  b2={B2}")
    print(f"  Ausgabe     : {OUT_DIR}/")
    print("=" * 62)

    for dname, loader, onames in DATASETS:
        print(f"\n{'='*62}")
        print(f"  Datensatz: {dname}  (Ausgaben: {onames})")
        print(f"{'='*62}")
        X, Y = loader()
        # Mehrdimensionale Ausgabe: ein Netz pro Ausgabe
        if isinstance(Y, np.ndarray) and Y.ndim == 2:
            for oi, oname in enumerate(onames):
                run_experiment(X, Y[:, oi], dname, oname, modes=modes)
        else:
            run_experiment(X, Y, dname, onames[0], modes=modes)

    print(f"\n{'='*62}")
    print("  Alle Experimente abgeschlossen.")
    print(f"  Plots gespeichert in: {OUT_DIR}/")
    print("=" * 62)


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="forward_once_regression_multiple",
        description="Train Forward-Once and/or Adam regressors per dataset.")
    ap.add_argument("--modes", type=str, default=",".join(MODES),
                    help=f"comma-separated modes to train: {', '.join(VALID_MODES)} "
                         f"(default: {','.join(MODES)})")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())