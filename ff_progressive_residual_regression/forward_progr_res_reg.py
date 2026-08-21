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
    input -> 64 -> 32 -> 16 -> 1  (ReLU versteckt, linearer Ausgang)

Forward-Once: Progressive Residual Regression (Predictive Coding) mit Input Skip
              Connections -- siehe ../.prompts/progr_residual_regression.md -- kombiniert
              mit einer echten Hinton Forward-Forward Kontrastivregel (siehe
              ../.prompts/ff_with_progr_res_regression.md). Jede Schicht bekommt weiterhin
              ihr eigenes progressives Residualziel und einen eigenen lokalen linearen
              Vorhersage-Kopf (Delta-Regel, siehe ForwardOnceRegressor unten), aber die
              Repraesentationsgewichte W[l] werden nicht mehr per analytischer
              Delta-Regel aktualisiert. Stattdessen bekommt jede Schicht einen positiven
              Durchlauf (richtiges Residualziel in die Eingabe eingespeist), dessen
              Goodness (Summe der quadrierten Aktivierungen) ueber eine Schwelle THETA
              maximiert wird, und einen negativen Durchlauf (verfaelschtes Residualziel,
              siehe make_negative_targets()), dessen Goodness unter THETA minimiert wird
              -- rein lokal pro Schicht, ohne Backprop durch die Schichten.
Adam:         Standard-Backpropagation mit Adam-Optimierer (lr=1e-3)

Plots:  results_comparison/<Datensatz>_<Ausgabe>_mse.png
        (Forward-Once Train/Test vs. Adam Train/Test ueber 200 Episoden)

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

HIDDEN    = [64, 32, 16]   # Versteckte Schichten (identisch fuer FO & Adam)
MAX_EP    = 200
SPLIT     = 0.20

# Forward-Once (Forward-Forward Kontrastivregel fuer W[l])
LR_FO     = 0.8e-2   # Lernrate fuer die kontrastive W[l]-Aktualisierung
LR_OUT    = 0.8e-2   # Lernrate der lokalen linearen Ausgangs-Koepfe (Delta-Regel, unveraendert)
GRAD_CLIP = 1.0
THETA     = 2.0      # Goodness-Schwellwert theta (gemeinsam fuer alle Schichten)
GAMMA     = 1.0      # Steilheit der logistischen FF-Verlustfunktion
BATCH_SIZE = 32       # Minibatch-Groesse; noetig, damit Negativbeispiele (siehe
                     # make_negative_targets) sinnvolle Batch-Statistiken/-Shuffles nutzen koennen
NEG_MODE  = "noise"   # "noise": Gauss-Rauschen skaliert mit std(batch); "shuffle": Residualziele
                     # werden ueber den Batch permutiert (siehe make_negative_targets)
NOISE_SCALE = 0.5     # Rauschstaerke relativ zu std(r_target) des aktuellen Batches/Schicht

# Adam
ADAM_LR   = 1e-3
B1, B2    = 0.9, 0.999
EPS_ADAM  = 1e-8

OUT_DIR   = "results_comparison"
MODELS_DIR = "trained_models"  # Directory to save best (lowest test-MSE) models

VALID_MODES = ("forward_once",) # "adam"
MODES = list(VALID_MODES)  # default: train both; override via --modes


# ─── Hilfsfunktionen ────────────────────────────────────────────────────────

def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-8)

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)

def bias_norm(h: np.ndarray) -> np.ndarray:
    """Haengt Bias-Neuron (Wert 1) an und normiert per L2."""
    return l2_norm(np.append(h, 1.0))


# ─── Negative-Target Generation (Focus 1, siehe ../.prompts/ff_with_progr_res_regression.md) ──

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_negative_targets(r_true: np.ndarray, mode: str = NEG_MODE,
                          noise_scale: float = NOISE_SCALE,
                          rng: np.random.Generator = None) -> np.ndarray:
    """
    Builds the negative residual targets r_negative for one layer's current batch of
    true progressive residual targets r_true (shape (B,)). Continuous regression has
    no discrete label to swap, so this mirrors the *pairing* idea in
    ff_playground/src/createPairs.py's createLabeledPairs() -- there every sample is
    re-paired with a mismatched sample's target to build a negative/contrastive
    example -- applied to the scalar residual target instead of raw feature rows:

      "noise":   r_negative = r_true + Gauss-Rauschen, dessen Standardabweichung
                 dynamisch mit std(r_true) des aktuellen Batches skaliert -- da die
                 Residuen in tieferen Schichten schrumpfen, schrumpft das injizierte
                 Rauschen automatisch mit.
      "shuffle": r_negative = eine zufaellige Permutation von r_true ueber den Batch,
                 d.h. jede Zeile bekommt das Residualziel einer *anderen* Zeile
                 zugewiesen -- die Kontinuierliche-Ziel-Entsprechung von
                 createLabeledPairs()'s ueber-Kreuz-Paarung, die die Korrelation
                 zwischen Eingabe x und Zielresiduum komplett aufbricht.
    """
    rng = rng or np.random.default_rng()
    if mode == "noise":
        std = float(np.std(r_true)) + 1e-8
        return r_true + rng.normal(0.0, noise_scale * std, size=r_true.shape)
    elif mode == "shuffle":
        return r_true[rng.permutation(len(r_true))]
    raise ValueError(f"unknown NEG_MODE: {mode!r}; choices: 'noise', 'shuffle'")


# ─── Forward-Once Regressor ─────────────────────────────────────────────────

class ForwardOnceRegressor:
    """
    Progressive Residual Regression (Predictive Coding) with Input Skip Connections
    (see ../.prompts/progr_residual_regression.md) trained with a true Hinton
    Forward-Forward contrastive rule for the representation weights W[l] (see
    ../.prompts/ff_with_progr_res_regression.md), parametrisiert ueber in_size:

      Architektur:  in_size -> 64 -> 32 -> 16  (jede Schicht besitzt einen eigenen
      lokalen linearen Vorhersage-Kopf; es gibt keine gemeinsame Ausgangsschicht --
      die Endvorhersage ist die Summe aller lokalen Vorhersagen). Unveraendert
      gegenueber der reinen Delta-Regel-Variante:

      Input Skip Connections: x_norm = bias_norm(x) wird einmal berechnet und bei
      jeder Schicht l > 0 zusaetzlich zur vorherigen Aktivierung mit eingespeist:
          h_in^(0)   = x_norm
          h_in^(l>0) = bias_norm(concat[h_acts^(l-1), x_norm]))

      Progressive Residuen: statt eines global geteilten Fehlers bekommt jede
      Schicht ihr eigenes Zielresiduum -- was die vorherigen Schichten schon erklaert
      haben, wird abgezogen, bevor die naechste Schicht dran ist:
          y_target^(0)   = y_true
          y_target^(l>0) = y_target^(l-1) - yhat_(l-1)
      Die Endvorhersage ist die Summe aller lokalen Vorhersagen: yhat = sum_l yhat_l.

      Lokaler Ausgangs-Kopf (linear, Delta-Lernregel, unveraendert):
          e_l = yhat_l - y_target^(l)
          yhat_l = w_out_list[l] . bias_norm(h_acts^(l)) + b_out_list[l]
          w_out_list[l] -= LR_OUT * clip(e_l) * bias_norm(h_acts^(l))
          b_out_list[l] -= LR_OUT * clip(e_l)

      NEU -- Forward-Forward Kontrastivregel fuer W[l] (ersetzt die alte analytische
      Delta-Regel-Aktualisierung von W[l]): jede Schicht bekommt eine eigene, um den
      Zielskalar erweiterte Eingabe, d.h. das Residualziel wird als zusaetzliche
      "Pseudo-Einheit" an h_in^(l) angehaengt, bevor die Vorwaertsaktivierung berechnet
      wird (daher hat W[l] eine Eingabezeile mehr als in der reinen Skip-Connection-
      Variante). Der *kanonische* Durchlauf (der die Aktivierung liefert, die an die
      naechste Schicht, den Ausgangs-Kopf und predict() weitergereicht wird) haelt
      diesen Zielkanal konstant auf 0 -- sowohl beim Training als auch bei der
      Inferenz, wo das wahre Residuum ohnehin unbekannt ist -- sodass Vorhersage und
      Skip-Connections vollkommen unveraendert bleiben.

      Fuer die W[l]-Aktualisierung selbst laeuft zusaetzlich, rein lokal je Schicht:
        Positiver Durchlauf (Zielkanal = wahres Residuum r_target^(l)):
          z_pos = append(h_in^(l), r_target^(l)) @ W[l];  h_pos = relu(z_pos)
          G_pos = sum(h_pos^2)                              (Goodness)
        Negativer Durchlauf (Zielkanal = verfaelschtes r_negative^(l), siehe
        make_negative_targets()):
          z_neg = append(h_in^(l), r_negative^(l)) @ W[l];  h_neg = relu(z_neg)
          G_neg = sum(h_neg^2)
        Kontrastiver logistischer Verlust (soll G_pos > THETA, G_neg < THETA):
          L = softplus(-GAMMA*(G_pos-THETA)) + softplus(GAMMA*(G_neg-THETA))
        W[l] wird per Gradientenabstieg auf L aktualisiert (kein Backprop durch
        andere Schichten -- der Gradient bleibt vollstaendig lokal in W[l]):
          W[l] -= LR_FO * mean_batch[ outer(aug_pos, GAMMA*(sigmoid(G_pos-THETA)-1)*2*h_pos*relu'(z_pos))
                                     + outer(aug_neg, GAMMA*sigmoid(G_neg-THETA)*2*h_neg*relu'(z_neg)) ]
    """

    def __init__(self, in_size: int):
        rng = np.random.default_rng(SEED)
        self.in_size = in_size
        self.sizes = [in_size] + HIDDEN        # z.B. [10, 64, 32, 16]
        self.nh    = len(self.sizes) - 1
        self.neg_rng = np.random.default_rng(SEED + 7)  # RNG fuer make_negative_targets()
        self.W: list = []
        self.w_out_list: list = []
        self.b_out_list: list = []
        for l in range(self.nh):
            if l == 0:
                fi = in_size + 1                        # x_norm = bias_norm(x)
            else:
                fi = self.sizes[l] + in_size + 2         # bias_norm(concat[h_acts^(l-1), x_norm])
            fi += 1                                      # + 1 fuer den angehaengten Zielkanal (FF)
            fo = self.sizes[l + 1]
            self.W.append(rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi))
            out_in = fo + 1                              # + bias-as-neuron fuer den Kopf
            self.w_out_list.append(rng.standard_normal(out_in) * np.sqrt(2.0 / out_in))
            self.b_out_list.append(0.0)

    def _forward(self, x: np.ndarray):
        """Kanonischer Durchlauf: Zielkanal konstant 0 (Ziel unbekannt/nicht genutzt) --
        identisch bei Training (fuer Ausgangs-Kopf & naechste Schicht) und Inferenz."""
        x_norm = bias_norm(x)   # skip-connection source, reused at every layer l > 0
        h_ins, acts, zs, h_out_norms, y_locals = [], [], [], [], []
        for l in range(self.nh):
            h_in = x_norm if l == 0 else bias_norm(np.concatenate([acts[l - 1], x_norm]))
            z = np.append(h_in, 0.0) @ self.W[l]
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

    def train_batch(self, X_batch: np.ndarray, y_batch: np.ndarray):
        """
        One Forward-Forward training step over a minibatch (true two-pass Hinton FF,
        see class docstring): a positive pass pushes each layer's goodness above THETA
        for the real progressive residual target, a negative pass pushes it below
        THETA for a corrupted target (make_negative_targets()) -- purely local per
        layer, no gradient ever crosses a layer boundary.
        """
        B = len(X_batch)
        all_h_ins = [[] for _ in range(self.nh)]
        all_targets = [[] for _ in range(self.nh)]   # r_target^(l) per sample

        # ── canonical pass per sample: collect h_in^(l)/r_target^(l), update the
        #    local output heads with the usual delta rule (progressive residual
        #    bookkeeping is unchanged) ──
        for b in range(B):
            _, _, _, h_ins, h_out_norms, y_locals = self._forward(X_batch[b])
            y_target = float(y_batch[b])
            for l in range(self.nh):
                all_h_ins[l].append(h_ins[l])
                all_targets[l].append(y_target)

                e = y_locals[l] - y_target
                ec = np.clip(e, -GRAD_CLIP, GRAD_CLIP)
                self.w_out_list[l] -= LR_OUT * ec * h_out_norms[l]
                self.b_out_list[l] -= LR_OUT * ec

                y_target -= y_locals[l]   # remaining residual for the next layer

        # ── Forward-Forward contrastive update of W[l], one layer at a time ──
        for l in range(self.nh):
            r_true = np.asarray(all_targets[l])
            r_neg = make_negative_targets(r_true, rng=self.neg_rng)
            grad_acc = np.zeros_like(self.W[l])

            for b in range(B):
                h_in = all_h_ins[l][b]

                aug_pos = np.append(h_in, r_true[b])
                z_pos = aug_pos @ self.W[l]
                h_pos = relu(z_pos)
                g_pos = float(np.sum(h_pos ** 2))
                s_pos = sigmoid(GAMMA * (g_pos - THETA))
                d_pos = GAMMA * (s_pos - 1.0) * 2.0 * h_pos * (z_pos > 0.0)
                grad_acc += np.outer(aug_pos, d_pos)

                aug_neg = np.append(h_in, r_neg[b])
                z_neg = aug_neg @ self.W[l]
                h_neg = relu(z_neg)
                g_neg = float(np.sum(h_neg ** 2))
                s_neg = sigmoid(GAMMA * (g_neg - THETA))
                d_neg = GAMMA * s_neg * 2.0 * h_neg * (z_neg > 0.0)
                grad_acc += np.outer(aug_neg, d_neg)

            grad = grad_acc / B
            gn = np.linalg.norm(grad)
            if gn > GRAD_CLIP:
                grad *= GRAD_CLIP / gn
            self.W[l] -= LR_FO * grad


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

    def train_sample(self, x: np.ndarray, y_true: float):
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
            self.mW[l] = B1 * self.mW[l] + (1 - B1) * dW
            self.vW[l] = B2 * self.vW[l] + (1 - B2) * dW ** 2
            self.mb[l] = B1 * self.mb[l] + (1 - B1) * db
            self.vb[l] = B2 * self.vb[l] + (1 - B2) * db ** 2
            # Bias-Korrektur
            mWh = self.mW[l] / (1.0 - B1 ** t)
            vWh = self.vW[l] / (1.0 - B2 ** t)
            mbh = self.mb[l] / (1.0 - B1 ** t)
            vbh = self.vb[l] / (1.0 - B2 ** t)
            # Parameterupdate
            self.W[l] -= ADAM_LR * mWh / (np.sqrt(vWh) + EPS_ADAM)
            self.b[l] -= ADAM_LR * mbh / (np.sqrt(vbh) + EPS_ADAM)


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
                   dname: str, oname: str, modes=MODES):
    """
    Trainiert die in `modes` gewaehlten Modelle ("forward_once", "adam", oder beide)
    je MAX_EP Episoden auf einem Datensatz und speichert einen Vergleichs-PNG-Plot.
    Forward-Once wird dabei minibatchweise (BATCH_SIZE) per Forward-Forward-
    Kontrastivregel trainiert (siehe ForwardOnceRegressor.train_batch()).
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
        for ep in range(1, MAX_EP + 1):
            perm = rng_fo.permutation(len(X_tr))
            for start in range(0, len(perm), BATCH_SIZE):
                batch_idx = perm[start:start + BATCH_SIZE]
                fo.train_batch(X_tr[batch_idx], y_trs[batch_idx])
            pt = np.array([fo.predict(x) for x in X_tr])
            pv = np.array([fo.predict(x) for x in X_te])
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

    # ── Adam ──────────────────────────────────────────────────────────────
    if "adam" in modes:
        ad      = AdamRegressor(in_sz)
        rng_ad  = np.random.default_rng(SEED + 1)   # gleiche Reihenfolge wie FO

        print(f"\n  [Adam] {tag}")
        for ep in range(1, MAX_EP + 1):
            perm = rng_ad.permutation(len(X_tr))
            for i in perm:
                ad.train_sample(X_tr[i], y_trs[i])
            pt = np.array([ad.predict(x) for x in X_tr])
            pv = np.array([ad.predict(x) for x in X_te])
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
        fo_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_forward_once.pkl")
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
        # ("Diabetes",          load_diabetes,          ["Progress"]),
        # ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
        # ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
        # ("Concrete",          load_concrete,          ["Compressive_Strength"]),
        # ("Airfoil",           load_airfoil,           ["Sound_Pressure"]),
        # ("Wine_Quality",      load_wine_quality,      ["Quality"]),
        # ("Bike_Sharing",      load_bike_sharing,      ["Count"]),
        # ("Auto_MPG",          load_auto_mpg,          ["MPG"]),
        ("California_Housing", load_california_housing, ["MedHouseVal"])
    ]

    print("=" * 62)
    print("  Forward-Once vs. Adam – Regression Benchmark")
    print(f"  Architektur : input -> {' -> '.join(str(h) for h in HIDDEN)} -> 1")
    print(f"  Episoden    : {MAX_EP}   |   Test-Anteil : {SPLIT*100:.0f} %")
    print(f"  Modi        : {modes}")
    if "forward_once" in modes:
        print(f"  FO  lr_fo={LR_FO}  lr_out={LR_OUT}  theta={THETA}  gamma={GAMMA}"
              f"  batch_size={BATCH_SIZE}  neg_mode={NEG_MODE}")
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