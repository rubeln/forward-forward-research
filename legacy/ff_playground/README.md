# ff_playground usage guide

This folder contains a small semi-supervised regression workflow based on the Siamese network implementation in this repository. The typical workflow is:

1. Prepare the dataset and pair files with createPairs.py.
2. Train the model with main.py, which trains backprop and forward-forward one after another.
3. Run predict.py to evaluate both trained models and compare the results.

## 1. Install dependencies

From the project root, install the required Python packages:

```bash
pip install -r requirements.txt
```

## 2. Prepare the data

Run createPairs.py first. By default it loads the California Housing dataset via sklearn's `fetch_california_housing()` (no local CSV needed), normalizes it, and creates the train/test/pair files used by the training and prediction scripts.

```bash
python src/createPairs.py
```

Pass `--csv_path` to switch datasets. It accepts either a path to a CSV file, or one of the built-in dataset keys (fetched via sklearn or downloaded from the UCI Machine Learning Repository, with an offline synthetic-data fallback if the download fails):

- `fetch_california_housing` (default) - California Housing, 8 features
- `diabetes` - Diabetes, 10 features
- `superconductivity` - Superconductivity, 81 features
- `concrete` - Concrete Compressive Strength, 8 features
- `airfoil` - Airfoil Self-Noise, 5 features
- `wine_quality` - Wine Quality (red), 11 features
- `bike_sharing` - Bike Sharing, 12 features
- `auto_mpg` - Auto MPG, 7 features

```bash
python src/createPairs.py --csv_path superconductivity
```

This will create folders under the dataset_double_random_different_num_labeled_multiple directory, including files such as:

- train_labeled_norm.csv
- train_unlabeled_norm.csv
- test_norm.csv
- pairs_norm.csv
- pairs_eval_norm.csv

## 3. Train the model

Run main.py once; it trains the Siamese network with backpropagation first, then with the forward-forward algorithm, for every configured number of labeled samples and split.

```bash
python src/main.py
```

The training script will:

- load the dataset splits created in step 2,
- train the model for the configured number of epochs, once per mode (backprop, then forward_forward),
- derive both the model's input size and the `<approach>` directory name automatically from `dataset_params.original_dataset_path` in config.yml (see src/utils/datasets.py's `get_approach_name`), so `model_params.in_channels` and `logging_params.approach` in config.yml don't need to be kept in sync manually when switching datasets,
- save the best and last model weights for each mode under its own folder in Saves/results/<approach>/<mode>/<num_labeled>/<split>/,
- write loss history and training artifacts to the same save directory,
- create a per-mode training plot at loss_history.png, plus a combined loss_comparison.png under Saves/results/<approach>/comparison/<num_labeled>/<split>/ that overlays both modes' MSE, triplet, and evaluation losses.

## 4. Generate predictions and inspect results

After training, run predict.py to load both saved models and produce predictions for each.

```bash
python src/predict.py
```

The prediction script will, for each trained mode:

- load the saved model from its parameters.yaml file,
- run inference on the test data,
- compute evaluation metrics,
- save predictions and metrics to Saves/results_comparison/<approach>/<num_labeled>/<split>/.

You can inspect the generated output files:

- metrics_backprop.csv / metrics_forward_forward.csv
- predictions_backprop.csv / predictions_forward_forward.csv
- comparison_summary.csv (mean MAE/MSE per mode)

Use `--approach`, `--num_labeled`, and `--split` to point predict.py at a different trained configuration. If `--approach` is omitted, it defaults to the dataset set in `dataset_params.original_dataset_path` of the config file pointed to by `--config` (default `../config.yml`), the same way main.py derives it.

## 5. Notes

- The default config and save paths in the scripts are examples. If you train with a different config file, pass the correct path with --config.
- If you want to try different numbers of labeled samples, update the configuration in config.yml before running the training step.
- Shared loss classes live in src/utils/contrastive.py. The shared dataset loader lives in src/utils/datasets.py (`load_raw_dataset` / `get_approach_name`) and is used by createPairs.py, main.py, and predict.py, so make sure `dataset_params.original_dataset_path` in config.yml matches whatever source you passed to createPairs.py's `--csv_path`.
- Source code lives under src/; run all commands from the ff_playground directory so the relative dataset/config/Saves paths resolve correctly.
