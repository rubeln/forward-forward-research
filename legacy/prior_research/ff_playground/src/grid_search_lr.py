#!/usr/bin/env python3
"""Grid search for the Forward-Forward mode's lr_fo/lr_out hyperparameters, per dataset.

Mirrors the "v2 Grid-Search" mentioned in
fo_basic/forward_once_regression_multiple_optimized_LR.py's DATASET_LR comment:
train several (lr_fo, lr_out) candidates for a reduced number of epochs and keep the
combination with the lowest validation (Eval MSE) loss. Results are persisted to
utils/dataset_lr.yml via utils.dataset_lr.save_dataset_lr(), which main.py reads through
utils.dataset_lr.get_dataset_lr(source) to automatically use the right lr_fo/lr_out for
whichever dataset is configured -- the same way approach/in_channels are already
auto-derived from the dataset in main.py.

Usage (run from ff_playground/src/, like main.py/createPairs.py):
    python grid_search_lr.py
    python grid_search_lr.py --datasets airfoil diabetes
    python grid_search_lr.py --datasets airfoil --epochs 20 --num_labeled 50
"""
import argparse
import itertools
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

from legacy.prior_research.ff_playground.src.utils.networkmodel import SiameseNetworkNew  # noqa: E402
from legacy.prior_research.ff_playground.src.utils.training_modes import train, train_triplet, validate  # noqa: E402
from legacy.prior_research.ff_playground.src.utils.datasets import APPROACH_NAMES, get_approach_name, get_output_names  # noqa: E402
from legacy.prior_research.ff_playground.src.utils.dataset_lr import save_dataset_lr  # noqa: E402
# main.py's get_dataLoaders is reused as-is so the grid search sees the exact same
# tuple/triplet/validation dataloaders that a real training run would use.
from legacy.prior_research.ff_playground.src.main import get_dataLoaders  # noqa: E402

BASE_CONFIG_PATH = os.path.join("..", "config.yml")
RESULTS_DIR = "grid_search_results"

# Candidate values chosen by judgement, covering roughly the same order-of-magnitude
# range as fo_basic/forward_once_regression_multiple_optimized_LR.py's
# per-dataset DATASET_LR entries (lr_fo ~1e-4..5e-3, lr_out ~5e-3..4e-2). 5x5 = 25
# combinations per dataset.
LR_FO_GRID = [1e-4, 3e-4, 8e-4, 2e-3, 5e-3]
LR_OUT_GRID = [5e-3, 1e-2, 2e-2, 3e-2, 4e-2]
GRID_EPOCHS = 10


def evaluate_combo(config, lr_fo, lr_out, epochs):
    """Train a fresh model with mode='forward_forward' for `epochs` epochs using the given
    (lr_fo, lr_out) and return the best (lowest) validation MSE seen across those epochs."""
    torch.manual_seed(config['logging_params']['manual_seed'])
    np.random.seed(config['logging_params']['manual_seed'])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SiameseNetworkNew(**config['model_params']).to(device)
    # forward_forward mode never uses the optimizer, but train()/train_triplet() still
    # require one to be passed.
    optimizer = torch.optim.Adam(model.parameters(), lr=config['exp_params']['LR'])

    train_dataloader_tuples, train_dataloader_triplet, val_dataloader = get_dataLoaders(
        model, config['exp_params']['num_posneg'], **config['dataset_params'])

    best_eval = float('inf')
    for _ in range(epochs):
        model.train()
        train(train_dataloader_tuples, model, optimizer, device, mode='forward_forward',
             lr_fo=lr_fo, lr_out=lr_out)
        train_triplet(train_dataloader_triplet, model, optimizer, device,
                     config['exp_params']['num_posneg'], mode='forward_forward',
                     lr_fo=lr_fo, lr_out=lr_out)
        model.eval()
        loss_val = validate(val_dataloader, model, device)
        best_eval = min(best_eval, loss_val)

    return best_eval


def run_create_pairs(python_exe, dataset):
    print(f"\n$ {python_exe} createPairs.py --csv_path {dataset}")
    result = subprocess.run([python_exe, "createPairs.py", "--csv_path", dataset], cwd=SCRIPT_DIR)
    if result.returncode != 0:
        raise RuntimeError(f"createPairs.py failed for dataset {dataset!r}")


def grid_search_dataset(dataset, base_config, num_labeled, split, epochs):
    """Run the full (lr_fo, lr_out) grid for one dataset and return
    (best_lr_fo, best_lr_out, best_eval_mse, results_df)."""
    config = yaml.safe_load(yaml.dump(base_config))  # cheap deep copy
    config["dataset_params"]["original_dataset_path"] = dataset

    # Multi-output datasets share one lr_fo/lr_out pair across all their outputs
    # (mirroring fo_basic' DATASET_LR, which is keyed by dataset name only),
    # so the grid search only needs to run against the first output.
    output_name = get_output_names(dataset)[0]
    approach = get_approach_name(dataset, output_name)
    config["logging_params"]["approach"] = approach

    base_dataset_path = "dataset_double_random_different_num_labeled_multiple"
    if output_name is not None:
        base_dataset_path = os.path.join(base_dataset_path, output_name)

    config["dataset_params"]["number"] = str(num_labeled)
    config["dataset_params"]["dataset_path"] = os.path.join(base_dataset_path, str(num_labeled), str(split))

    train_labeled_path = os.path.join(config["dataset_params"]["dataset_path"], "train_labeled_norm.csv")
    columns = pd.read_csv(train_labeled_path, nrows=0).columns
    config["model_params"]["in_channels"] = len(columns) - 2  # minus "index" and target columns

    rows = []
    best_lr_fo, best_lr_out, best_eval = None, None, float('inf')
    for lr_fo, lr_out in itertools.product(LR_FO_GRID, LR_OUT_GRID):
        eval_mse = evaluate_combo(config, lr_fo, lr_out, epochs)
        print(f"  [{approach}] lr_fo={lr_fo:.1e}  lr_out={lr_out:.1e}  ->  Eval MSE={eval_mse:.4f}")
        rows.append({"lr_fo": lr_fo, "lr_out": lr_out, "eval_mse": eval_mse})
        if eval_mse < best_eval:
            best_lr_fo, best_lr_out, best_eval = lr_fo, lr_out, eval_mse

    results_df = pd.DataFrame(rows)
    out_dir = os.path.join(RESULTS_DIR, approach)
    os.makedirs(out_dir, exist_ok=True)
    results_path = os.path.join(out_dir, "grid_search.csv")
    results_df.to_csv(results_path, index=True, index_label="index")
    print(f"  Grid search results saved to {results_path}")

    return best_lr_fo, best_lr_out, best_eval, results_df


def add_arguments():
    ap = argparse.ArgumentParser(
        description="Grid search lr_fo/lr_out for the Forward-Forward mode, per dataset.")
    ap.add_argument("--datasets", nargs="+", default=list(APPROACH_NAMES.keys()),
                    help="Dataset keys to grid search (default: all built-in keys: "
                         + ", ".join(APPROACH_NAMES.keys()) + ").")
    ap.add_argument("--config", dest="base_config", default=BASE_CONFIG_PATH,
                    help="Base config.yml to derive per-dataset settings from.")
    ap.add_argument("--python", default=sys.executable,
                    help="Python executable used for the createPairs.py subprocess call.")
    ap.add_argument("--epochs", type=int, default=GRID_EPOCHS,
                    help=f"Epochs per candidate during the search (default: {GRID_EPOCHS}; "
                         "kept low, like the reference script's '50 Ep' v2 search, since "
                         "only the relative ranking between candidates matters here).")
    ap.add_argument("--num_labeled", type=int, default=None,
                    help="Labeled-sample count to search on (default: the smallest value "
                         "in config.yml's dataset_params.num_labeled_samples, for speed).")
    ap.add_argument("--split", type=int, default=0,
                    help="Dataset split index to search on (default: 0).")
    ap.add_argument("--skip_create_pairs", action="store_true",
                    help="Skip regenerating dataset_double_random_different_num_labeled_multiple/ "
                         "via createPairs.py (use if it is already prepared for these datasets).")
    ap.add_argument("--lr_fo_grid", type=float, nargs="+", default=None,
                    help=f"Override the lr_fo candidate grid (default: {LR_FO_GRID}).")
    ap.add_argument("--lr_out_grid", type=float, nargs="+", default=None,
                    help=f"Override the lr_out candidate grid (default: {LR_OUT_GRID}).")
    return ap.parse_args()


def main():
    global LR_FO_GRID, LR_OUT_GRID
    args = add_arguments()
    if args.lr_fo_grid:
        LR_FO_GRID = args.lr_fo_grid
    if args.lr_out_grid:
        LR_OUT_GRID = args.lr_out_grid

    with open(args.base_config, "r") as f:
        base_config = yaml.safe_load(f)

    num_labeled = args.num_labeled or min(base_config["dataset_params"]["num_labeled_samples"])

    summary = []
    for dataset in args.datasets:
        print(f"\n{'=' * 80}\nDataset: {dataset}\n{'=' * 80}")
        if not args.skip_create_pairs:
            run_create_pairs(args.python, dataset)

        best_lr_fo, best_lr_out, best_eval, _ = grid_search_dataset(
            dataset, base_config, num_labeled, args.split, args.epochs)

        save_dataset_lr(dataset, best_lr_fo, best_lr_out)
        print(f"  Best: lr_fo={best_lr_fo:.1e}  lr_out={best_lr_out:.1e}  "
              f"(Eval MSE={best_eval:.4f}) -- saved to utils/dataset_lr.yml")
        summary.append({"dataset": dataset, "lr_fo": best_lr_fo, "lr_out": best_lr_out,
                        "eval_mse": best_eval})

    summary_df = pd.DataFrame(summary)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n{'=' * 80}\nSummary saved to {summary_path}\n{'=' * 80}")
    print(summary_df)


if __name__ == "__main__":
    main()
