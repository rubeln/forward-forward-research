# Workspace Instructions

This workspace contains a small set of Python workflows rather than a single packaged application. The main code paths are in [ff_playground](ff_playground) and [DML-S2R](DML-S2R); [toy-example](toy-example) is a separate California Housing demo, and [regression_datasets](regression_datasets) contains supporting scripts and outputs.

## Working Style

- Prefer the existing scripts and README guidance instead of introducing new abstractions.
- Keep changes local to the target subproject unless the user explicitly asks for a cross-cutting refactor.
- Link to the existing READMEs for operational details instead of duplicating them: [ff_playground/README.md](ff_playground/README.md), [DML-S2R/README.md](DML-S2R/README.md), and [toy-example/README.md](toy-example/README.md).

## Execution Conventions

- Run scripts from the project subdirectory they belong to (e.g. `ff_playground/`), because many paths are relative to that folder even though the code itself lives under `src/`.
- For the main semi-supervised pipeline, the usual flow is `createPairs.py` first, then `main.py`, then `predict.py` (in `ff_playground/src/`).
- `ff_playground/config.yml` is the primary configuration entrypoint for the current workflow.
- The scripts write model artifacts and metrics into `Saves/`, `results/`, `results_california/`, and similar folder trees, so preserve those conventions unless the user asks otherwise.

## Codebase Pitfalls

- CSV files generally treat the last column as the target label and expect an `index` column when loaded.
- Several scripts hard-code dataset and save paths, so verify relative paths before changing them.
- The training scripts are looped over labeled-sample counts and splits; avoid collapsing that structure unless the task explicitly asks for it.
- There is no repo-wide automated test harness in the workspace; validate by running the relevant script or a narrow slice of it.

## Useful Entry Points

- [ff_playground/src/main.py](ff_playground/src/main.py)
- [ff_playground/src/createPairs.py](ff_playground/src/createPairs.py)
- [ff_playground/src/predict.py](ff_playground/src/predict.py)
- [ff_playground/src/networkmodel.py](ff_playground/src/networkmodel.py)
- [ff_playground/src/training_modes.py](ff_playground/src/training_modes.py)
- [toy-example/forward_once_california.py](toy-example/forward_once_california.py)
- [toy-example/predict_forward_once.py](toy-example/predict_forward_once.py)
