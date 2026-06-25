# ff_playground usage guide

This folder contains a small semi-supervised regression workflow based on the Siamese network implementation in this repository. The typical workflow is:

1. Prepare the dataset and pair files with createPairs.py.
2. Train the model with main.py in the desired mode.
3. Run predict.py to evaluate the trained model and inspect the results.

## 1. Install dependencies

From the project root, install the required Python packages:

```bash
pip install -r requirements.txt
```

## 2. Prepare the data

Run createPairs.py first. This script reads the CSV dataset, normalizes it, and creates the train/test/pair files used by the training and prediction scripts.

```bash
python createPairs.py
```

This will create folders under the dataset_double_random_different_num_labeled_multiple directory, including files such as:

- train_labeled_norm.csv
- train_unlabeled_norm.csv
- test_norm.csv
- pairs_norm.csv
- pairs_eval_norm.csv

## 3. Train the model

You can then run main.py in different training modes.

### Backprop mode

```bash
python main.py --mode backprop
```

### Forward-forward mode

```bash
python main.py --mode forward_forward
```

The training script will:

- load the dataset splits created in step 2,
- train the model for the configured number of epochs,
- save the best and last model weights under the corresponding folder in Saves,
- write loss history and training artifacts to the same save directory,
- create a training plot at loss_history.png that you can open to inspect the learning curve.

## 4. Generate predictions and inspect results

After training, run predict.py to load the saved model and produce predictions.

```bash
python predict.py --mode backprop
```

For forward-forward training, use the same command with the matching config and the forward-forward mode:

```bash
python predict.py --mode forward_forward
```

The prediction script will:

- load the saved model from the provided parameters file,
- run inference on the test data,
- compute evaluation metrics,
- save predictions and metrics to the Saves/results/100 directory.

You can inspect the generated output files:

- metrics.csv or metrics_ff.csv
- predictions.csv or predictions_ff.csv

## 5. Notes

- The default config and save paths in the scripts are examples. If you train in a different folder, pass the correct path with --config.
- If you want to try different numbers of labeled samples, update the configuration in configs/config.yml before running the training step.
- The workflow is designed to be run from the ff_playground directory.
