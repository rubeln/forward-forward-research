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

Run createPairs.py first. By default it loads the California Housing dataset via sklearn's `fetch_california_housing()` (no local CSV needed), normalizes it, and creates the train/test/pair files used by the training and prediction scripts. Pass `--csv_path` with a file path to use a different dataset from a CSV file instead.

```bash
python src/createPairs.py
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
- save the best and last model weights for each mode under its own folder in Saves/<approach>/<mode>/<num_labeled>/<split>/,
- write loss history and training artifacts to the same save directory,
- create a per-mode training plot at loss_history.png, plus a combined loss_comparison.png under Saves/<approach>/comparison/<num_labeled>/<split>/ that overlays both modes' MSE, triplet, and evaluation losses.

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

Use `--approach`, `--num_labeled`, and `--split` to point predict.py at a different trained configuration.

## 5. Notes

- The default config and save paths in the scripts are examples. If you train with a different config file, pass the correct path with --config.
- If you want to try different numbers of labeled samples, update the configuration in config.yml before running the training step.
- Shared loss classes live in src/utils/contrastive.py. The shared dataset loader (`fetch_california_housing` or a CSV path) lives in src/utils/datasets.py and is used by both createPairs.py and predict.py, so make sure `dataset_params.original_dataset_path` in config.yml matches whatever source you passed to createPairs.py's `--csv_path`.
- Source code lives under src/; run all commands from the ff_playground directory so the relative dataset/config/Saves paths resolve correctly.
