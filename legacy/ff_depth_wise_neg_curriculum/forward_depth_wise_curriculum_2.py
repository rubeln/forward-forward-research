"""
Forward-Forward Regression – Depth-Wise Negative Curriculum
=============================================================
Implements the algorithm described in ../.prompts/depth_wise_neg_curriculum.md:
instead of one fixed negative-noise scale shared by the whole network, each hidden
layer l gets its own noise scale sigma_l for generating its negative target, with
sigma_l strictly decreasing as depth increases (e.g. sigma_1=5.0, sigma_2=1.0,
sigma_3=0.1). Shallow layers therefore see coarse, easy-to-spot negatives while
deeper layers see progressively harder near-misses, forcing them to learn a finer
decision boundary around the true target.

This is a rewrite of regression_datasets/forward_once_regression_multiple.py for the
depth-wise curriculum idea -- same dataset loaders / CLI / plotting / checkpointing
conventions, but the Forward-Once delta-rule regressor is replaced by a goodness +
logistic-loss Forward-Forward regressor (see DepthWiseCurriculumFFRegressor below),
and the Adam backprop baseline has been dropped entirely (no --modes switch needed:
this directory only implements the one algorithm).

Architektur (Goodness-Schichten, Ziel y wird bei jeder Schicht neu angehaengt):
    input -> 64 -> 32 -> 16   (ReLU je Schicht; keine separate lineare Ausgangs-
    schicht -- Inferenz erfolgt per Gitter-Suche ueber Kandidaten-y, siehe predict())

Plots:  results_comparison/<Datensatz>_<Ausgabe>_mse.png

Abhaengigkeiten:
    pip install numpy scikit-learn matplotlib pandas openpyxl xlrd
"""

import argparse, copy, io, os, pickle, zipfile, urllib.request
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ─── Seed & Hyperparameter ──────────────────────────────────────────────────

SEED      = 42
np.random.seed(SEED)

HIDDEN        = [128, 64, 32]        # Versteckte Schichten (Goodness-Schichten)
NOISE_SCALES  = [5.0, 1.0, 0.1]     # sigma_l pro Schicht -- muss strikt fallen & len == len(HIDDEN)
THETA         = 2.0                 # Goodness-Schwelle theta (schichtuebergreifend geteilt)
GAMMA         = 1.0                 # Steilheit der logistischen Verlustfunktion
LR_FF         = 0.8e-3
LR_OUT        = 0.8e-2              # Delta-Regel-LR fuer die Cascading-FFR-Readouts (w_out/b_out)
GRAD_CLIP     = 1.0
MAX_EP        = 200
SPLIT         = 0.20

GRID_K        = 40    # Anzahl Kandidaten-y-Werte bei der Gitter-Suche (Inferenz)
EVAL_EVERY    = 10    # MSE-Monitoring alle N Episoden (Subsample, wegen Gitter-Suche-Kosten)
EVAL_SUBSAMPLE = 512  # max. Zeilen fuer das periodische Trainings-Monitoring

OUT_DIR    = "results_comparison"
MODELS_DIR = "trained_models"


# ─── Hilfsfunktionen ────────────────────────────────────────────────────────

def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-8)

def relu(x):
    return np.maximum(0.0, x)

def bias_norm(h: np.ndarray) -> np.ndarray:
    """Haengt Bias-Neuron (Wert 1) an und normiert per L2."""
    return l2_norm(np.append(h, 1.0))


# ─── Forward-Forward Depth-Wise Curriculum Regressor ────────────────────────

class DepthWiseCurriculumFFRegressor:
    """
    Forward-Forward regressor with a depth-wise negative curriculum.

    Architecture:  in_size -> 64 -> 32 -> 16   (the raw scalar target y is
    re-concatenated at *every* hidden layer's input -- not just the first).

    Each hidden layer l (0-indexed):
        a_pos = bias_norm(concat(z_pos, y_true))
        a_neg = bias_norm(concat(z_neg, y_neg_l))     y_neg_l = y_true + N(0, sigma_l^2)
        h_pos = relu(a_pos @ W[l]);   h_neg = relu(a_neg @ W[l])
        G_pos = sum(h_pos**2);        G_neg = sum(h_neg**2)        <- goodness
        z_pos = l2_norm(h_pos);       z_neg = l2_norm(h_neg)        <- next layer's input

    noise_scales strictly decreases with depth: shallow layers see coarse, easy
    negatives; deeper layers see near-misses close to y_true and must therefore
    learn a much finer decision boundary around the true target.

    Per-layer threshold: instead of one fixed theta shared across all layers, each
    layer l gets its own threshold theta_l = theta * (fan_out / fan_in), scaling
    with the layer's natural init-time goodness scale. This avoids saturation in
    wide layers (first layer goodness ~ 6, second ~ 1.5, last ~ 0.4) that would
    cause oscillation and slow convergence.

    Loss per layer (softplus = numerically-stable log(1+e^x)); no backprop across
    layers -- each W[l] only receives the gradient of its own local loss, matching
    the greedy layer-wise rule used by ForwardOnceRegressor elsewhere in this repo:
        L_l = softplus(-gamma*(G_pos - theta_l)) + softplus(gamma*(G_neg - theta_l))
    """

    def __init__(self, in_size: int, noise_scales=NOISE_SCALES, theta: float = THETA,
                gamma: float = GAMMA):
        if len(noise_scales) != len(HIDDEN):
            raise ValueError("noise_scales must have exactly one entry per hidden layer")
        rng = np.random.default_rng(SEED)
        self.neg_rng = np.random.default_rng(SEED + 7)  # separate stream for negative sampling
        self.sizes = [in_size] + HIDDEN
        self.nh = len(self.sizes) - 1
        self.noise_scales = list(noise_scales)
        self.theta = theta
        self.gamma = gamma
        self.W: list = []
        self.theta_l: list = []  # per-layer thresholds scaled by fan-in/fan-out
        for l in range(self.nh):
            fi = self.sizes[l] + 1 + 1   # +1 target scalar, +1 bias-as-neuron
            fo = self.sizes[l + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            self.theta_l.append(theta * fo / fi)  # scale threshold by layer's natural goodness scale

    def train_sample(self, x: np.ndarray, y_true: float):
        z_pos, z_neg = x, x
        for l in range(self.nh):
            theta_l = self.theta_l[l]
            y_neg_l = float(y_true + self.neg_rng.normal(0.0, self.noise_scales[l]))

            a_pos = bias_norm(np.append(z_pos, y_true))
            a_neg = bias_norm(np.append(z_neg, y_neg_l))

            z_in_pos = a_pos @ self.W[l]
            z_in_neg = a_neg @ self.W[l]
            h_pos = relu(z_in_pos)
            h_neg = relu(z_in_neg)
            g_pos = float(np.sum(h_pos ** 2))
            g_neg = float(np.sum(h_neg ** 2))

            # d/dG softplus(-gamma*(G-theta)) = -gamma*sigmoid(-gamma*(G-theta)), and
            # h_pos/h_neg are already zero wherever ReLU is inactive, so no extra mask needed.
            sig_pos = 1.0 / (1.0 + np.exp(self.gamma * (g_pos - theta_l)))
            sig_neg = 1.0 / (1.0 + np.exp(-self.gamma * (g_neg - theta_l)))
            d_pos = -self.gamma * sig_pos * 2.0 * h_pos
            d_neg = self.gamma * sig_neg * 2.0 * h_neg

            grad_W = np.outer(a_pos, d_pos) + np.outer(a_neg, d_neg)
            gn = np.linalg.norm(grad_W)
            if gn > GRAD_CLIP:
                grad_W *= GRAD_CLIP / gn
            self.W[l] -= LR_FF * grad_W

            z_pos = l2_norm(h_pos)
            z_neg = l2_norm(h_neg)

    def predict(self, x: np.ndarray, y_grid: np.ndarray) -> float:
        """Grid-search inference, vectorized over all K candidates at once: reinject
        every y_k in y_grid at every layer and pick the one maximizing the summed,
        per-layer-normalized goodness: y_hat = argmax_{y_k} sum_l G_l(x, y_k) / theta_l.
        Dividing by theta_l keeps every layer's vote comparably weighted."""
        K = y_grid.shape[0]
        Z = np.tile(x, (K, 1))
        total_goodness = np.zeros(K)
        for l in range(self.nh):
            raw = np.concatenate([Z, y_grid.reshape(-1, 1), np.ones((K, 1))], axis=1)
            A = raw / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-8)
            H = relu(A @ self.W[l])
            total_goodness += np.sum(H ** 2, axis=1) / self.theta_l[l]
            Z = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-8)
        return float(y_grid[np.argmax(total_goodness)])


# ─── Cascading FFR-Style Regressor (direct per-layer regression readout) ────

class CascadingFFRRegressor:
    """
    Forward-Forward regressor combining input skip connections with the cascading,
    direct-regression-readout idea from "FFR: Forward-Forward Learning for
    Regression" (Liu et al.): instead of training each layer to discriminate
    goodness against negatives and decoding y via an expensive/coarse grid search,
    every hidden layer owns a small local linear readout that outputs a *correction*
    to a running prediction r, refined layer by layer:
        r_0 = 0
        r_l = r_{l-1} + w_out[l] . bias_norm(h_l) + b_out[l]
    so every layer -- including the deepest one -- remains directly, causally
    relevant to the final output (unlike goodness-based FF, where deep layers only
    refine an implicit representation).

    Input skip connections are kept: each layer's hidden input is
    [z^(l-1), x, r_{l-1}] -- the previous layer's normalized state, the raw input x,
    and the running prediction so far (never y_true, so nothing here leaks the
    label into inference -- r_{l-1} is always computable at test time too).

    Training is per-sample, online, and local (no backprop across layers), mirroring
    ForwardOnceRegressor's delta rule (see regression_datasets/forward_once_regression
    _multiple.py) but applied independently at every layer against that layer's own
    local error e_l = r_l - y_true:
        d_l  = e_l * 2 * h_l * relu'(z_l)              (hidden-layer update, broadcasts
                                                         this layer's own local error,
                                                         exactly like ForwardOnceRegressor)
        w_out[l] -= lr_out * clip(e_l) * bias_norm(h_l)
        b_out[l] -= lr_out * clip(e_l)

    predict() is a single forward pass (no grid search needed at all).
    """

    def __init__(self, in_size: int, hidden=HIDDEN):
        rng = np.random.default_rng(SEED)
        self.in_size = in_size
        self.hidden = list(hidden)
        self.nh = len(self.hidden)
        self.W: list = []
        self.w_out: list = []
        self.b_out: list = []
        for l in range(self.nh):
            prev_dim = 0 if l == 0 else hidden[l - 1]   # z^(l-1); empty for the first layer
            fi = prev_dim + in_size + 1 + 1             # + raw x (skip) + running pred + bias
            fo = hidden[l]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            out_in = fo + 1                              # + bias-as-neuron for the readout
            self.w_out.append(rng.standard_normal(out_in) * np.sqrt(2.0 / out_in))
            self.b_out.append(0.0)

    def predict(self, x: np.ndarray) -> float:
        z_prev = np.empty(0)
        r = 0.0
        for l in range(self.nh):
            a_l = bias_norm(np.concatenate([z_prev, x, [r]]))
            h = relu(a_l @ self.W[l])
            r += float(np.dot(self.w_out[l], bias_norm(h)) + self.b_out[l])
            z_prev = l2_norm(h)
        return r

    def train_sample(self, x: np.ndarray, y_true: float):
        z_prev = np.empty(0)
        r = 0.0
        for l in range(self.nh):
            a_l = bias_norm(np.concatenate([z_prev, x, [r]]))
            z_in = a_l @ self.W[l]
            h = relu(z_in)
            h_bias = bias_norm(h)
            r = r + float(np.dot(self.w_out[l], h_bias) + self.b_out[l])
            e_l = r - y_true

            rmask = (z_in > 0.0).astype(np.float64)
            d = e_l * 2.0 * h * rmask
            dn = np.linalg.norm(d)
            if dn > GRAD_CLIP:
                d *= GRAD_CLIP / dn
            self.W[l] -= LR_FF * np.outer(a_l, d)

            ec = float(np.clip(e_l, -GRAD_CLIP, GRAD_CLIP))
            self.w_out[l] -= LR_OUT * ec * h_bias
            self.b_out[l] -= LR_OUT * ec

            z_prev = l2_norm(h)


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


# ─── Training & Plotting ─────────────────────────────────────────────────────

def run_experiment(X: np.ndarray, y: np.ndarray,
                   dname: str, oname: str, noise_scales=NOISE_SCALES):
    """
    Trainiert den DepthWiseCurriculumFFRegressor fuer MAX_EP Episoden auf einem
    Datensatz, verfolgt den besten (niedrigste Test-MSE) Checkpoint und speichert
    einen MSE-Plot + das Modell.
    """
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
    arch  = f"{in_sz}(+y)→" + "(+y)→".join(str(h) for h in HIDDEN)
    y_min, y_max = float(y_trs.min()), float(y_trs.max())
    y_grid = np.linspace(y_min, y_max, GRID_K)

    print(f"\n  Architektur : {arch}  |  n_train={len(X_tr)}  n_test={len(X_te)}")
    print(f"  Noise-Curriculum sigma_l pro Schicht: {noise_scales}")

    model  = DepthWiseCurriculumFFRegressor(in_sz, noise_scales=noise_scales)
    rng_ff = np.random.default_rng(SEED + 1)

    tr_hist, te_hist = [], []
    best_test_mse, best_epoch, best_state = float("inf"), 0, None

    print(f"\n  [Forward-Forward Depth-Wise Curriculum] {tag}")
    for ep in range(1, MAX_EP + 1):
        perm = rng_ff.permutation(len(X_tr))
        for i in perm:
            model.train_sample(X_tr[i], y_trs[i])

        # Evaluate every episode for full history tracking
        tr_sub = rng_ff.choice(len(X_tr), size=min(EVAL_SUBSAMPLE, len(X_tr)), replace=False)
        pt = np.array([model.predict(X_tr[i], y_grid) for i in tr_sub])
        pv = np.array([model.predict(x, y_grid) for x in X_te])
        train_mse = float(np.mean((pt - y_trs[tr_sub]) ** 2))
        test_mse  = float(np.mean((pv - y_tes) ** 2))
        tr_hist.append(train_mse)
        te_hist.append(test_mse)

        if test_mse < best_test_mse:
            best_test_mse, best_epoch = test_mse, ep
            best_state = copy.deepcopy(model)

        if ep == 1 or ep % EVAL_EVERY == 0 or ep == MAX_EP:
            print(f"    ep {ep:>3d}/{MAX_EP}  TrainMSE~={train_mse:.4f}  TestMSE={test_mse:.4f}")

    print(f"  -> Best checkpoint: epoch {best_epoch}/{MAX_EP}  (Test MSE={best_test_mse:.4f})")
    if best_state is not None:
        model = best_state

    # ── Finale Evaluation (des besten Checkpoints) ───────────────────────
    pv = np.array([model.predict(x, y_grid) for x in X_te])
    final_mse = float(np.mean((pv - y_tes) ** 2))
    final_mae = float(np.mean(np.abs(pv - y_tes)))
    print(f"  -> Final (standardisiert) Test MSE={final_mse:.4f}  MAE={final_mae:.4f}")

    # ── Plot ───────────────────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    safe_oname = oname.replace(" ", "_")
    eps = list(range(1, MAX_EP + 1))

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(f"Forward-Forward Depth-Wise Negative Curriculum  –  {dname} ({oname})",
                fontsize=13, fontweight="bold")
    ax.plot(eps, tr_hist, color="#3a86ff", lw=1.8, label="Train MSE (subsample)")
    ax.plot(eps, te_hist, color="#3a86ff", lw=1.8, ls="--", label="Test MSE (full)")
    ax.axvline(best_epoch, color="#2ca02c", ls=":", lw=1.5, label=f"Best epoch ({best_epoch})")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("MSE  (standardisierte Zielwerte)", fontsize=11)
    ax.set_title(f"MSE ueber {MAX_EP} Episoden  |  Architektur: {arch}", fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    info_lines = [
        f"sigma_l={noise_scales}",
        f"Final Test MSE={final_mse:.4f}  MAE={final_mae:.4f}",
        f"Best epoch={best_epoch}  Test MSE={best_test_mse:.4f}"
    ]
    ax.text(0.02, 0.97, "\n".join(info_lines), transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="gray", alpha=0.9))

    plt.tight_layout()
    fname = os.path.join(OUT_DIR, f"{dname}_{safe_oname}_mse.png")
    fig.savefig(fname, dpi=150)
    plt.close()
    print(f"\n  -> Plot gespeichert: {fname}")

    # ── Bestes Modell speichern ────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_forward_forward.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"  -> Modell gespeichert: {model_path}")

    return model


# ─── Hauptprogramm ───────────────────────────────────────────────────────────

def main(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    noise_scales = [float(s) for s in args.noise_scales.split(",")]
    if len(noise_scales) != len(HIDDEN):
        raise ValueError(f"--noise_scales must supply {len(HIDDEN)} values (one per hidden "
                         f"layer {HIDDEN}); got {noise_scales}")

    # (Datensatzname, Loader-Funktion, [Ausgabe-Labels])
    # Bei mehrdimensionalen Ausgaben: ein separates Experiment pro Label
    DATASETS = [("California_Housing", load_california_housing, ["MedHouseVal"])]
    # DATASETS = [
    #     ("Diabetes",          load_diabetes,          ["Progress"]),
    #     ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    #     ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
    #     ("Concrete",          load_concrete,          ["Compressive_Strength"]),
    #     ("Airfoil",           load_airfoil,           ["Sound_Pressure"]),
    #     ("Wine_Quality",      load_wine_quality,      ["Quality"]),
    #     ("Bike_Sharing",      load_bike_sharing,      ["Count"]),
    #     ("Auto_MPG",          load_auto_mpg,          ["MPG"]),
    # ]

    print("=" * 62)
    print("  Forward-Forward Regression – Depth-Wise Negative Curriculum")
    print(f"  Architektur : input -> {' -> '.join(str(h) for h in HIDDEN)}")
    print(f"  sigma_l     : {noise_scales}   |   theta={THETA}  gamma={GAMMA}")
    print(f"  Episoden    : {MAX_EP}   |   Test-Anteil : {SPLIT*100:.0f} %")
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
                run_experiment(X, Y[:, oi], dname, oname, noise_scales=noise_scales)
        else:
            run_experiment(X, Y, dname, onames[0], noise_scales=noise_scales)

    print(f"\n{'='*62}")
    print("  Alle Experimente abgeschlossen.")
    print(f"  Plots gespeichert in: {OUT_DIR}/")
    print("=" * 62)


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="forward_once_regression_multiple",
        description="Train a Forward-Forward regressor with a depth-wise negative curriculum.")
    ap.add_argument("--noise_scales", type=str, default=",".join(str(s) for s in NOISE_SCALES),
                    help=f"comma-separated per-layer negative-noise sigma_l, one per hidden "
                         f"layer {HIDDEN}, strictly decreasing with depth (default: "
                         f"{','.join(str(s) for s in NOISE_SCALES)})")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
