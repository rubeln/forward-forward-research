"""
predict.py – Multiple training runs of ForwardOnceRegressor on California Housing
==================================================================================
Trains the model N_RUNS times (each with a different seed) and saves predictions
to results_california/predictions.csv in the same format as predictions.csv:

  index, real, predicted, error, run
"""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import forward_once_california as foc

N_RUNS = 5


def train_and_predict(X_train_s, y_train_norm, X_test_s, seed):
    """Train a fresh ForwardOnceRegressor with `seed` and return predictions
    in standardised (normalised) space on X_test_s."""
    # Temporarily override the module-level SEED so the model is initialised
    # with weights that differ across runs.
    original_seed = foc.SEED
    foc.SEED = seed
    net = foc.ForwardOnceRegressor()
    foc.SEED = original_seed  # restore immediately after construction

    rng = np.random.default_rng(seed)
    for _ in range(foc.MAX_EPISODES):
        perm = rng.permutation(len(X_train_s))
        for i in perm:
            net.train_sample(X_train_s[i], y_train_norm[i])

    return np.array([net.predict(x) for x in X_test_s])


def main():
    print("=" * 62)
    print("  ForwardOnce predict.py – California Housing")
    print(f"  {N_RUNS} runs  x  {foc.MAX_EPISODES} episodes each")
    print("=" * 62)

    # ── Load & split data (same split as forward_once_california.py) ─────────
    X, y = foc.load_california()
    n_samples = len(X)
    rng = np.random.default_rng(foc.SEED)
    idx = rng.permutation(n_samples)
    n_test = int(n_samples * foc.TEST_SPLIT)
    X_test,  y_test  = X[idx[:n_test]],  y[idx[:n_test]]
    X_train, y_train = X[idx[n_test:]], y[idx[n_test:]]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    y_mean = float(y_train.mean())
    y_std  = float(y_train.std())
    y_train_norm = (y_train - y_mean) / y_std

    print(f"\n  Train samples : {len(X_train)}")
    print(f"  Test  samples : {len(X_test)}\n")

    # ── Run training loop ────────────────────────────────────────────────────
    all_predictions = []
    metrics_rows    = []

    for run in range(N_RUNS):
        run_seed = foc.SEED + run
        print(f"Run {run + 1}/{N_RUNS}  (seed={run_seed}) ...")

        preds_norm = train_and_predict(X_train_s, y_train_norm, X_test_s, seed=run_seed)
        preds  = preds_norm * y_std + y_mean
        errors = np.abs(y_test - preds)

        mae  = float(errors.mean())
        rmse = float(np.sqrt(((y_test - preds) ** 2).mean()))
        print(f"  MAE={mae:.4f}  RMSE={rmse:.4f}")

        run_df = pd.DataFrame({
            "real":      y_test,
            "predicted": preds,
            "error":     errors,
            "run":       run,
        })
        all_predictions.append(run_df)
        metrics_rows.append({"MAE": mae, "RMSE": rmse})

    # ── Save predictions ─────────────────────────────────────────────────────
    os.makedirs(foc.OUTPUT_DIR, exist_ok=True)

    predictions_path = os.path.join(foc.OUTPUT_DIR, "predictions.csv")
    combined = pd.concat(all_predictions, ignore_index=True)
    combined.to_csv(predictions_path, index=True, index_label="index")
    print(f"\nPredictions saved to {predictions_path}")

    # ── Save per-run metrics ─────────────────────────────────────────────────
    metrics_path = os.path.join(foc.OUTPUT_DIR, "metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=True, index_label="index")
    print(f"Metrics    saved to {metrics_path}")


if __name__ == "__main__":
    main()
