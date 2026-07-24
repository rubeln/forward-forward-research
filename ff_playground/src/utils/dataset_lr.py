"""Per-dataset lr_fo/lr_out lookup for the Forward-Forward training mode.

Mirrors regression_datasets/forward_once_regression_multiple_optimized_LR.py's
DATASET_LR dict (a hand-tuned lr_fo/lr_out pair per dataset, found via a "v2 Grid-Search").
Here the tuned values are persisted to dataset_lr.yml (in this same directory) instead of
being hard-coded, so grid_search_lr.py can (re-)populate them per dataset without editing
source code. main.py calls get_dataset_lr(source) to automatically pick the right
lr_fo/lr_out for whichever dataset is configured -- the same way it already auto-derives
logging_params.approach and model_params.in_channels from the dataset.

Datasets that have not been grid-searched yet (or custom CSV paths) fall back to the
pipeline's historical defaults (0.8e-3, 0.8e-2).
"""
import os

import yaml

DEFAULT_LR_FO = 0.8e-3
DEFAULT_LR_OUT = 0.8e-2

_LR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_lr.yml")


def _load_lr_table():
    if not os.path.exists(_LR_FILE):
        return {}
    with open(_LR_FILE, "r") as f:
        data = yaml.safe_load(f) or {}
    return {source: tuple(pair) for source, pair in data.items()}


def get_dataset_lr(source):
    """Return the tuned (lr_fo, lr_out) pair for `source` (a
    dataset_params.original_dataset_path value), or the historical defaults if `source`
    has no entry in dataset_lr.yml yet."""
    table = _load_lr_table()
    return table.get(source, (DEFAULT_LR_FO, DEFAULT_LR_OUT))


def save_dataset_lr(source, lr_fo, lr_out):
    """Persist a tuned (lr_fo, lr_out) pair for `source`, merging with any existing
    entries so re-running the grid search for one dataset doesn't clobber the results
    already found for others."""
    table = _load_lr_table()
    table[source] = (float(lr_fo), float(lr_out))
    with open(_LR_FILE, "w") as f:
        yaml.dump({k: list(v) for k, v in table.items()}, f)
