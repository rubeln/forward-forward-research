"""
predict_forward_once.py – Load saved models and predict California Housing values
==================================================================================
Loads models trained by forward_once_california.py, runs predictions on the first
1000 test samples, and writes:

  results/predictions.csv  –  index, real, predicted, error, run
  results/metrics.csv      –  index, MAE, MSE
"""

import os
import pickle

import numpy as np
import pandas as pd

import forward_once_california as foc
from forward_once_california import ForwardOnceRegressor

RESULTS_DIR = "results"


def main():
    print("=" * 62)
    print("  ForwardOnce predict.py – California Housing")
    print("=" * 62)

    if not os.path.exists(foc.MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"No saved models found at '{foc.MODEL_SAVE_PATH}'. "
            "Run forward_once_california.py first."
        )

    # ── Load models and test data ────────────────────────────────────────────
    with open(foc.MODEL_SAVE_PATH, "rb") as f:
        data = pickle.load(f)

    models = data["models"]
    scaler = data["scaler"]
    y_mean = data["y_mean"]
    y_std  = data["y_std"]
    X_test = data["X_test"][:1000]
    y_test = data["y_test"][:1000]

    X_test_s = scaler.transform(X_test)

    print(f"  Loaded {len(models)} model(s) from {foc.MODEL_SAVE_PATH}")
    print(f"  Predicting on {len(X_test)} samples\n")

    # ── Predict ──────────────────────────────────────────────────────────────
    all_predictions = []
    metrics_rows    = []

    for run, net in enumerate(models):
        preds_norm = np.array([net.predict(x) for x in X_test_s])
        preds  = preds_norm * y_std + y_mean
        errors = np.abs(y_test - preds)

        mae = float(errors.mean())
        mse = float(((y_test - preds) ** 2).mean())
        print(f"  Run {run + 1}/{len(models)}  MAE={mae:.4f}  MSE={mse:.4f}")

        all_predictions.append(pd.DataFrame({
            "real":      y_test,
            "predicted": preds,
            "error":     errors,
            "run":       run,
        }))
        metrics_rows.append({"MAE": mae, "MSE": mse})

    # ── Save results ─────────────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)

    predictions_path = os.path.join(RESULTS_DIR, "predictions.csv")
    pd.concat(all_predictions, ignore_index=True).to_csv(
        predictions_path, index=True, index_label="index"
    )
    print(f"\n  Predictions saved to {predictions_path}")

    metrics_path = os.path.join(RESULTS_DIR, "metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(
        metrics_path, index=True, index_label="index"
    )
    print(f"  Metrics    saved to {metrics_path}")


if __name__ == "__main__":
    main()
