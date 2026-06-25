# toy-example usage guide

This folder contains a small forward-once regression example for the California Housing dataset.

## What the scripts do

- forward_once_california.py trains a simple regression model from scratch.
- predict_forward_once.py loads the saved model and shows the prediction results.

## 1. Install dependencies

From the project root, install the required packages:

```bash
pip install -r requirements.txt
```

## 2. Train the model

Run the training script first:

```bash
python forward_once_california.py
```

This script:

- loads the California Housing data (or uses a built-in fallback if download is unavailable),
- standardizes the input features and target values,
- trains several ForwardOnceRegressor models with a simple forward-once learning rule,
- saves the trained models to results_california/trained_models.pkl,
- writes training history to results_california/mse_history.csv, mse_history.png, and mse_history.pdf.

## 3. Generate predictions and inspect results

After training, run:

```bash
python predict_forward_once.py
```

This script:

- loads the saved model from results_california/trained_models.pkl,
- predicts values for the first 1000 test samples,
- computes MAE and MSE for each run,
- saves the outputs to results/predictions.csv and results/metrics.csv.

## Output files

After the training and prediction steps, you should see:

- results_california/trained_models.pkl
- results_california/mse_history.csv
- results_california/mse_history.png
- results_california/mse_history.pdf
- results/predictions.csv
- results/metrics.csv

## Notes

- The scripts are meant to be run from the toy-example directory.
- The example is intentionally simple and is meant to illustrate the forward-once training idea rather than serve as a production-ready regression pipeline.
