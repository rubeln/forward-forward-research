"""
Forward-Once Regressionsnetz – California Housing Dataset
=========================================================
Architektur: 8 → 64 → 32 → 16 → 1 (lineares Ausgangs-Neuron)

Jeder Eingangsvektor wird L2-normiert.

Forward-Once Lernregel fuer jede versteckte Schicht l:
  Goodness  g     = sum(h^2)                 (Summe der quadrierten Aktivierungen)
  Fehler    e     = y_pred - y_true           (Vorhersagefehler)
  delta           = e * 2 * h * relu_prime(z) (proportional zum Fehler)
  W[l]           -= lr_fo * outer(h_in, delta)
  b[l]           -= lr_fo * delta

  Positiver Fehler (e > 0): W aendert sich so, dass Goodness sinkt
  Negativer Fehler (e < 0): W aendert sich so, dass Goodness steigt

Ausgangsschicht - lineares Neuron mit Delta-Lernregel:
  y_pred  = w_out . h_last + b_out
  w_out  -= lr_out * e * h_last
  b_out  -= lr_out * e

MSE-Historie ueber 100 Episoden wird als CSV, PNG und PDF gespeichert.
"""

import csv
import os
import pickle

import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)

# ──────────────────────────────────────────────────────────────────────────────
# 1.  Hyperparameter & Architektur
# ──────────────────────────────────────────────────────────────────────────────

LAYER_SIZES  = [8, 64, 32, 16]    # Eingang (8 Features) + versteckte Schichten
N_HIDDEN     = len(LAYER_SIZES) - 1
LR_FO        = 0.8e-3   # Forward-Once Lernrate (Goodness-Update, hidden layers)
LR_OUT       = 0.8e-2   # Delta-Lernrate (lineares Ausgangs-Neuron)
GRAD_CLIP    = 1.0    # Max. Norm eines Gewichts-Updates (verhindert Exploding Gradients)
MAX_EPISODES = 200
TEST_SPLIT   = 0.20   # 20 % Testdaten
N_LABELED    = 100    # Anzahl der genutzten Trainingssamples
N_RUNS       = 5

OUTPUT_DIR      = "results_california"
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "trained_models.pkl")

# ──────────────────────────────────────────────────────────────────────────────
# 2.  Datensatz laden
# ──────────────────────────────────────────────────────────────────────────────

def load_california():
    """Laedt den California-Housing-Datensatz aus sklearn (mit Fallback)."""
    try:
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        print("  Datensatz geladen via sklearn.datasets.fetch_california_housing")
        print(f"  Features: {list(d.feature_names)}")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception:
        pass

    # Fallback: synthetische Daten mit realistischer California-Housing-Struktur
    # 8 Features: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Lat, Long
    print("[WARN] Download nicht moeglich – synthetische California-Housing-Daten.")
    rng = np.random.default_rng(0)
    n = 20640
    MedInc     = np.clip(rng.lognormal(1.0, 0.8, n), 0.5, 15.0)
    HouseAge   = rng.uniform(1, 52, n)
    AveRooms   = np.clip(rng.lognormal(1.6, 0.4, n), 1.0, 20.0)
    AveBedrms  = np.clip(AveRooms / rng.uniform(3, 6, n), 0.5, 5.0)
    Population = np.clip(rng.lognormal(6.5, 1.0, n), 3, 35682)
    AveOccup   = np.clip(rng.lognormal(1.1, 0.4, n), 1.0, 20.0)
    Latitude   = rng.uniform(32.5, 42.0, n)
    Longitude  = rng.uniform(-124.5, -114.3, n)
    X = np.column_stack([MedInc, HouseAge, AveRooms, AveBedrms,
                         Population, AveOccup, Latitude, Longitude])
    # Ziel: Hauspreis (in 100k$), vereinfacht linear + Rauschen
    y = np.clip(0.45 * MedInc + 0.01 * HouseAge + rng.normal(0, 0.5, n), 0.15, 5.0)
    print(f"  Features: MedInc, HouseAge, AveRooms, AveBedrms, "
          f"Population, AveOccup, Latitude, Longitude")
    return X, y


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Hilfsfunktionen
# ──────────────────────────────────────────────────────────────────────────────

def l2_norm(x):
    """L2-Normierung eines Vektors auf Einheitslaenge."""
    return x / (np.linalg.norm(x) + 1e-8)


def relu(x):
    return np.maximum(0.0, x)


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Forward-Once Regressionsnetz
# ──────────────────────────────────────────────────────────────────────────────

class ForwardOnceRegressor:
    """
    Feed-Forward-Regressionsnetz:
      - Versteckte Schichten: Forward-Once-Goodness-Lernregel
      - Ausgangs-Neuron:      lineares Neuron mit Delta-Lernregel
    Architektur: 13 -> 64 -> 32 -> 16 -> 1  (ReLU in allen versteckten Schichten)
    """

    def __init__(self):
        rng = np.random.default_rng(SEED)

        # Gewichtsmatrizen und Bias-Vektoren der versteckten Schichten
        self.W = []
        self.b = []
        for l in range(N_HIDDEN):
            fan_in  = LAYER_SIZES[l]
            fan_out = LAYER_SIZES[l + 1]
            # He-Initialisierung
            self.W.append(
                rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)
            )
            self.b.append(np.zeros(fan_out))

        # Lineares Ausgangs-Neuron
        self.w_out = (rng.standard_normal(LAYER_SIZES[-1])
                      * np.sqrt(2.0 / LAYER_SIZES[-1]))
        self.b_out = 0.0

    # ── Interner Vorwaertsdurchlauf ───────────────────────────────────────────
    def _forward(self, x):
        """
        Interner Vorwaertsdurchlauf; gibt
          (y_pred, acts, zs, h_ins) zurueck:
          acts  = ReLU-Aktivierungen jeder Schicht
          zs    = Vor-Aktivierungen  (fuer relu'(z))
          h_ins = Eingaenge je Schicht (fuer das aeussere Produkt beim Update)
        """
        h = l2_norm(x)          # L2-normierter Eingangsvektor
        h_ins = [h.copy()]
        acts  = []
        zs    = []

        for l in range(N_HIDDEN):
            z = h @ self.W[l] + self.b[l] # matrix multiplication
            h = relu(z) # sigmoid function
            zs.append(z) 
            acts.append(h)
            h_ins.append(h.copy())   # wird als Eingang der naechsten Schicht benoetigt

        y_pred = float(np.dot(self.w_out, acts[-1]) + self.b_out) # Skalarprodukt
        return y_pred, acts, zs, h_ins

    # ── Vorhersage (ohne Gewichts-Update) ────────────────────────────────────
    def predict(self, x):
        y_pred, *_ = self._forward(x)
        return y_pred

    # ── Training (ein Sample) ─────────────────────────────────────────────────
    def train_sample(self, x, y_true):
        """
        Vorwaertsdurchlauf + Forward-Once-Update (hidden) + Delta-Update (Ausgang).
        Gibt den skalaren Vorhersagefehler e = y_pred - y_true zurueck.
        """
        y_pred, acts, zs, h_ins = self._forward(x)
        e = y_pred - float(y_true)          # Vorhersagefehler e = y_pred - y_true

        # ── (a) Forward-Once Goodness-Update fuer jede versteckte Schicht ────
        #
        #   Goodness  g = sum(h^2)
        #   dg/dW_ij  = 2 * h_j * relu'(z_j) * h_in_i
        #
        #   Gewuenschte Aenderung der Goodness: Delta_g = -lr_fo * e
        #     e > 0 (Schaetzung zu hoch) => Goodness sinkt  => W aendert sich
        #                                   entgegen dem Gradienten von g
        #     e < 0 (Schaetzung zu tief) => Goodness steigt => W aendert sich
        #                                   in Richtung des Gradienten von g
        #
        #   Update:  W[l] -= lr_fo * e * outer(h_in, 2*h*relu'(z))
        #            b[l]  -= lr_fo * e * 2*h*relu'(z)
        #
        for l in range(N_HIDDEN):
            rmask = (zs[l] > 0.0).astype(np.float64)   # relu'(z) in {0, 1}
            delta = e * 2.0 * acts[l] * rmask            # proportional zu e
            # Gradient Clipping: delta auf maximale Norm begrenzen
            delta_norm = np.linalg.norm(delta)
            if delta_norm > GRAD_CLIP:
                delta = delta * (GRAD_CLIP / delta_norm)
            self.W[l] -= LR_FO * np.outer(h_ins[l], delta)
            self.b[l]  -= LR_FO * delta

        # ── (b) Delta-Lernregel fuer das lineare Ausgangs-Neuron ─────────────
        #
        #   Verlust:  L = 0.5 * e^2
        #   dL/dw_out = e * h_last
        #   dL/db_out = e
        #
        e_clipped = np.clip(e, -GRAD_CLIP, GRAD_CLIP)
        self.w_out -= LR_OUT * e_clipped * acts[-1]
        self.b_out -= LR_OUT * e_clipped

        return e


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Ergebnisse speichern
# ──────────────────────────────────────────────────────────────────────────────

def save_results(mse_train, mse_test):
    """Speichert die MSE-Historie als CSV, PNG und PDF."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    episodes = list(range(1, len(mse_train) + 1))

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_path = os.path.join(OUTPUT_DIR, "mse_history.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "mse_train", "mse_test"])
        for ep, tr, te in zip(episodes, mse_train, mse_test):
            writer.writerow([ep, f"{tr:.6f}", f"{te:.6f}"])
    print(f"  CSV  gespeichert : {csv_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        "Forward-Once Regressionsnetz – MSE Verlauf (California Housing)",
        fontsize=13, fontweight="bold"
    )

    ax.plot(episodes, mse_train,
            color="#3a86ff", linewidth=1.8, label="Train MSE")
    ax.plot(episodes, mse_test,
            color="#ff6b6b", linewidth=1.8, linestyle="--", label="Test MSE")

    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("MSE  (standardisierte Zielwerte)", fontsize=11)
    ax.set_title(f"MSE ueber {MAX_EPISODES} Episoden", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Finalen MSE annotieren
    last_ep = episodes[-1]
    ax.annotate(
        f"Train MSE final: {mse_train[-1]:.4f}\n"
        f" Test  MSE final: {mse_test[-1]:.4f}",
        xy=(last_ep, mse_test[-1]),
        xytext=(last_ep * 0.55, max(mse_test[:50]) * 0.7),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="gray"),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
    )

    plt.tight_layout()

    png_path = os.path.join(OUTPUT_DIR, "mse_history.png")
    pdf_path = os.path.join(OUTPUT_DIR, "mse_history.pdf")
    fig.savefig(png_path, dpi=150)
    fig.savefig(pdf_path)
    plt.close()
    print(f"  PNG  gespeichert : {png_path}")
    print(f"  PDF  gespeichert : {pdf_path}")


# ──────────────────────────────────────────────────────────────────────────────
# 6.  Hauptprogramm
# ──────────────────────────────────────────────────────────────────────────────

def main():
    global SEED
    arch_str = " -> ".join(str(s) for s in LAYER_SIZES) + " -> 1 (linear)"
    print("=" * 62)
    print("  Forward-Once Regressionsnetz  -  California Housing")
    print("=" * 62)
    print(f"  Architektur   : {arch_str}")
    print(f"  LR (hidden)   : {LR_FO}   LR (output) : {LR_OUT}")
    print(f"  Episoden      : {MAX_EPISODES}   Test-Anteil : {TEST_SPLIT*100:.0f} %")
    print(f"  L2-Normierung : Eingangsvektor jedes Samples")
    print("=" * 62)

    # ── Daten laden & aufteilen ───────────────────────────────────────────────
    X, y = load_california()
    n_samples = len(X)
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(n_samples)
    n_test  = int(n_samples * TEST_SPLIT)
    X_test,  y_test  = X[idx[:n_test]],  y[idx[:n_test]]
    X_train, y_train = X[idx[n_test:]], y[idx[n_test:]]

    # Feature-Standardisierung (Fit nur auf Trainingsdaten)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Zielwerte standardisieren (mu=0, sigma=1) – Fit nur auf Trainingsdaten
    y_mean = y_train.mean()
    y_std  = y_train.std()
    y_train_s = (y_train - y_mean) / y_std
    y_test_s  = (y_test  - y_mean) / y_std

    # Auf die ersten N_LABELED Trainingssamples beschraenken
    X_train   = X_train[:N_LABELED]
    y_train_s = y_train_s[:N_LABELED]

    print(f"\n  Trainingssamples : {len(X_train)} (begrenzt auf N_LABELED={N_LABELED})")
    print(f"  Testsamples      : {len(X_test)}")
    print(f"  Preis-Mittelwert : {y_mean:.2f} (100k$)   Preis-Std : {y_std:.2f} (100k$)")
    print()

    # ── Training (N_RUNS Modelle) ─────────────────────────────────────────────
    trained_models = []
    mse_train_hist = []
    mse_test_hist  = []

    for run in range(N_RUNS):
        run_seed = SEED + run
        run_rng  = np.random.default_rng(run_seed)
        original_seed = SEED
        SEED = run_seed
        net = ForwardOnceRegressor()
        SEED = original_seed

        print(f"\nRun {run + 1}/{N_RUNS}  (seed={run_seed})")
        run_mse_train = []
        run_mse_test  = []

        for ep in range(1, MAX_EPISODES + 1):
            perm = run_rng.permutation(len(X_train))
            for i in perm:
                net.train_sample(X_train[i], y_train_s[i])

            preds_train = np.array([net.predict(x) for x in X_train])
            preds_test  = np.array([net.predict(x) for x in X_test])
            mse_tr = float(np.mean((preds_train - y_train_s) ** 2))
            mse_te = float(np.mean((preds_test  - y_test_s)  ** 2))
            run_mse_train.append(mse_tr)
            run_mse_test.append(mse_te)

            if ep == 1 or ep % 50 == 0:
                rmse_orig = float(
                    np.sqrt(np.mean((preds_test * y_std + y_mean - y_test) ** 2))
                )
                print(
                    f"  Episode {ep:>3d}/{MAX_EPISODES}"
                    f"  |  Train-MSE: {mse_tr:7.4f}"
                    f"  |  Test-MSE:  {mse_te:7.4f}"
                    f"  |  Test-RMSE: {rmse_orig:.4f} (100k$)"
                )

        final_preds = np.array([net.predict(x) for x in X_test]) * y_std + y_mean
        rmse_final  = float(np.sqrt(np.mean((final_preds - y_test) ** 2)))
        mae_final   = float(np.mean(np.abs(final_preds - y_test)))
        print(f"  => MAE: {mae_final:.4f}  RMSE: {rmse_final:.4f}")

        trained_models.append(net)
        mse_train_hist = run_mse_train  # save last run's history for the plot
        mse_test_hist  = run_mse_test

    print()
    print("=" * 62)
    print("  Training abgeschlossen!")
    print("=" * 62)

    # ── Modell speichern ─────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(MODEL_SAVE_PATH, "wb") as f:
        pickle.dump({
            "models": trained_models,
            "scaler": scaler,
            "y_mean": float(y_mean),
            "y_std":  float(y_std),
            "X_test": X_test,
            "y_test": y_test,
        }, f)
    print(f"\n  Modell gespeichert: {MODEL_SAVE_PATH}")

    # ── Ergebnisse speichern ─────────────────────────────────────────────────
    print("\nSpeichere Ergebnisse ...")
    save_results(mse_train_hist, mse_test_hist)
    print("\n  Fertig!")


if __name__ == "__main__":
    main()
