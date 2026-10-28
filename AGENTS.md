# Workspace Instructions

This workspace contains a small set of Python workflows rather than a single packaged application. The main code paths are in the legacy dir under [ff_playground](ff_playground) and [DML-S2R](DML-S2R); [toy-example](toy-example) is a separate California Housing demo, and [fo_basic](fo_basic) contains supporting scripts and outputs.

## Working Style

- Prefer the existing scripts and README guidance instead of introducing new abstractions.
- Keep changes local to the target subproject unless the user explicitly asks for a cross-cutting refactor.
- Link to the existing READMEs for operational details instead of duplicating them: [ff_playground/README.md](ff_playground/README.md), [DML-S2R/README.md](DML-S2R/README.md), and [toy-example/README.md](toy-example/README.md).

## Execution Conventions

- Run scripts from the project subdirectory they belong to (e.g. `ff_playground/`), because many paths are relative to that folder even though the code itself lives under `src/`.
- For the main semi-supervised pipeline, the usual flow is `createPairs.py` first, then `main.py`, then `predict.py` (in `ff_playground/src/`).
- `ff_playground/config.yml` is the primary configuration entrypoint for the current workflow.
- `dataset_params.original_dataset_path` in config.yml selects the dataset: either one of the built-in keys (`fetch_california_housing`, `diabetes`, `superconductivity`, `concrete`, `airfoil`, `wine_quality`, `bike_sharing`, `auto_mpg`, loaded via sklearn/UCI with an offline synthetic fallback) or a path to a CSV file. `createPairs.py`'s `--csv_path` accepts the same values. See `ff_playground/src/utils/datasets.py`.
- `model_params.in_channels` and `logging_params.approach` are auto-derived at runtime by `main.py`/`predict.py` from the selected dataset (feature count and `get_approach_name()`, respectively) and no longer need to be set in config.yml.
- The scripts write model artifacts and metrics into `Saves/`, `results/`, `results_california/`, and similar folder trees, so preserve those conventions unless the user asks otherwise.

## Codebase Pitfalls

- CSV files generally treat the last column as the target label and expect an `index` column when loaded.
- Several scripts hard-code dataset and save paths, so verify relative paths before changing them.
- The training scripts are looped over labeled-sample counts and splits; avoid collapsing that structure unless the task explicitly asks for it.
- Switching `dataset_params.original_dataset_path` requires re-running `createPairs.py` before `main.py`/`predict.py`, since prepared pair data always lands in the same `dataset_double_random_different_num_labeled_multiple/` tree regardless of dataset.
- There is no repo-wide automated test harness in the workspace; validate by running the relevant script or a narrow slice of it. The workspace's `.venv`s have broken `torch`/`scipy` installs (missing `_ctypes`), but system `python3.12` has working `pandas`/`numpy`/`sklearn` and can be used for smoke-testing non-torch code.

## Useful Entry Points

- [legacy/ff_playground/src/main.py](legacy/ff_playground/src/main.py)
- [legacy/ff_playground/src/createPairs.py](legacy/ff_playground/src/createPairs.py)
- [legacy/ff_playground/src/predict.py](legacy/ff_playground/src/predict.py)
- [legacy/ff_playground/src/networkmodel.py](legacy/ff_playground/src/networkmodel.py)
- [legacy/ff_playground/src/training_modes.py](legacy/ff_playground/src/training_modes.py)
- [legacy/ff_playground/src/utils/datasets.py](legacy/ff_playground/src/utils/datasets.py)
- [toy-example/forward_once_california.py](toy-example/forward_once_california.py)
- [toy-example/predict_forward_once.py](toy-example/predict_forward_once.py)
