# Forward-Forward for Regression: Research Code

Code of the bachelor's thesis on improving Hinton's Forward-Forward (FF) algorithm for regression on small tabular
benchmarks. Every method that trains with local, layer-wise updates and no backpropagation is called an *FF method*
in the thesis; they are compared against a backpropagation (Adam) baseline.

| Label | Folder | What it is |
|---|---|---|
| **FF-Base** | [fo_basic/](fo_basic) (`forward_once` mode) | Plain local-learning baseline: one global error, one output head, online updates, `input -> 64 -> 32 -> 16 -> 1`, no backprop. |
| **Adam-Base** | [fo_basic/](fo_basic) (`adam_mb32` mode) | Same network trained with backprop and Adam, mini-batches of 32. |
| **FF-RCT** | [fo_rct/](fo_rct) | FF-Base plus input skip connections and residual cascade targets (every layer has its own head trained on what the shallower layers left unexplained). |
| **FF-RGL** | [ff_residual_goodness_landscape/](ff_residual_goodness_landscape) | Residual Goodness Landscape: a true FF method with a goodness function, contrastive scoring of candidate residual values and local updates. Has ablation variants (see [RGL variants](#rgl-variants)). |

All methods use the same 12 datasets (14 regression targets), the same 80/20 split per seed, the same
standardisation and the same hidden sizes `(64, 32, 16)`, so their results are directly comparable.
The whole code base is pure NumPy (plus pandas, scikit-learn, scipy and matplotlib for data handling and plotting).

## Contents

1. [Repository structure](#repository-structure)
2. [Setup](#setup)
3. [Quick start](#quick-start)
4. [`run_all.py`: training, prediction and analysis](#run_allpy-training-prediction-and-analysis)
5. [`run_figures.py`: figures and tables](#run_figurespy-figures-and-tables)
6. [Running a single method by hand](#running-a-single-method-by-hand)
7. [RGL variants](#rgl-variants)
8. [Evaluation protocol, seeds and output files](#evaluation-protocol-seeds-and-output-files)
9. [Datasets](#datasets)
10. [Legacy projects](#legacy-projects)
11. [Known limitations](#known-limitations)

## Repository structure

```
.
├── run_all.py                    generate data -> train -> predict -> analyse, for named pipelines
├── run_figures.py                regenerates every figure and table from the existing results
├── fo_basic/                     FF-Base and Adam-Base
│   ├── forward_once_regression_multiple.py   trains the modes (also holds the dataset loaders)
│   ├── predict.py                            evaluates the trained models (MAE / RMSE per seed)
│   ├── fig_layer_error.py, fig_spectrum.py   per-layer error and covariance-spectrum figures
│   └── perf_tracker.py                       FLOP / memory counter
├── fo_rct/                       FF-RCT: model.py, data.py, train.py, predict.py, fig_*.py, perf_tracker.py
├── ff_residual_goodness_landscape/   FF-RGL
│   ├── generate_data.py          builds the per-seed splits (data/*.npz)
│   ├── model.py, train.py, predict.py, perf_tracker.py
│   ├── plotting/                 figure scripts (layer error, spectrum, gradient signal, softmax target)
│   └── README.md                 detailed description of the RGL design
├── plots/                        cross-method analysis scripts and, after a run, their output
│   ├── export_summary.py         unified results file -> plots/summary/
│   ├── compare_algorithms.py     comparison CSVs -> plots/comparisons/
│   ├── plot_comparison.py        renders those CSVs as table images
│   ├── fig_layer1_share.py, fig_depth_collapse.py
│   ├── make_summary_tables/make_summary_tables.py   LaTeX / Markdown tables from plots/summary/
│   └── thesis_numbers.py, thesis_appendix.py, _thesis_*.sh   helpers for the thesis text (need the thesis folder)
├── datasets/                     UJIIndoorLoc CSVs (used by the code) and pre-parsed copies of the other datasets
├── legacy/                       earlier projects, not supported (see below)
├── .prompts/                     design specs and notes that produced the projects (AGENTS.md = overall context)
├── pyproject.toml                Python version and ruff settings
└── requirements.txt              see "Setup"
```

Every active project follows the same pipeline: *(generate data) -> train -> predict*, and each stores its artifacts
next to its scripts in folders that are git-ignored (`data/`, `data_cache/`, `trained_models/`, `results*/`,
`performance/`). `plots/` holds both the scripts (tracked) and their output (ignored).
`perf_tracker.py` is the same file in all three active projects.

## Setup

Python 3.10 or newer (developed with 3.11).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy scikit-learn matplotlib openpyxl xlrd
```

[requirements.txt](requirements.txt) is a leftover of the legacy projects (it lists torch and geo packages) and is
**not** needed for the active code; the packages above are.

The first run downloads most datasets from the UCI repository / scikit-learn, so an internet connection is needed.
`fo_rct` and `ff_residual_goodness_landscape` cache the parsed arrays in their own `data_cache/`; `fo_basic` downloads
again on every run. For offline use, copy the files from [datasets/](datasets) (`*.npz`) into
`fo_rct/data_cache/` and `ff_residual_goodness_landscape/data_cache/`.

There is no automated test suite. To check an installation, run a method on one small dataset, for example
`python3 train.py --datasets Diabetes --epochs 20 && python3 predict.py --datasets Diabetes --seeds 1` inside
`fo_rct/` or `ff_residual_goodness_landscape/` (after `generate_data.py` for the latter).

## Quick start

The root scripts find the repository relative to their own file and can be started from any directory. They run every
step with the interpreter that started them.

```bash
# 1. Train and evaluate the three main methods (FF-Base + Adam-Base, FF-RCT, FF-RGL), 5 seeds each
python3 run_all.py

# 2. Additionally: the controls / ablations and the analysis (summary export + tables)
python3 run_all.py --include-controls

# 3. Figures and tables from the results
python3 run_figures.py
```

Full runs (12 datasets, 200 epochs, 5 seeds, all controls) take a long time. Use `--dry-run` to see what would run, and
`--seeds 1` or a single dataset (see [Running a single method by hand](#running-a-single-method-by-hand)) for quick checks.

## `run_all.py`: training, prediction and analysis

[run_all.py](run_all.py) runs *pipelines*. A pipeline is a list of steps, each executed from its own project folder.
A failing step does not stop the others; failures are listed at the end and set the exit code.

| Pipeline (`--projects`) | Group | Steps | Produces |
|---|---|---|---|
| `fo_rct` | main | `train.py` -> `predict.py` | FF-RCT |
| `ff_residual_goodness_landscape` | main | `generate_data.py` -> `train.py` -> `predict.py` | FF-RGL |
| `fo_basic` | main | `forward_once_regression_multiple.py` -> `predict.py` | FF-Base and Adam-Base (default modes `forward_once,adam_mb32`) |
| `fo_basic_mb32` | control | same scripts with `--modes adam_mb32` | Adam with mini-batches of 32 (see [Known limitations](#known-limitations)) |
| `rgl_val` | control | RGL `train.py --val-split` -> `predict.py --val-split` | FF-RGL-Val |
| `rgl_noresidual` | control | RGL `train.py --variant noresidual` -> `predict.py` | FF-RGL-NoResidual |
| `rgl_noskip` | control | RGL `train.py --variant noskip` -> `predict.py` | FF-RGL-NoSkip |
| `rgl_noresidual_noskip` | control | RGL `train.py --variant noresidual_noskip` -> `predict.py` | FF-RGL-NoResidual-NoSkip |
| `export` | analysis | `plots/export_summary.py` | `plots/summary/` (all methods, all common seeds) |
| `tables` | analysis | `plots/make_summary_tables/make_summary_tables.py` (4 runs) | `plots/summary/tables/` (`.tex` and `.md`) |

Default selection: `fo_rct`, `ff_residual_goodness_landscape`, `fo_basic`. Pipelines always run in the order of the
table above.

| Option | Meaning |
|---|---|
| `--projects a,b` | Run only these pipelines (names from the table). |
| `--include-controls` | Add all controls and the two analysis pipelines to the selection. |
| `--seeds N` | Number of seeds per training method (default 5: seeds 42 to 46). |
| `--first-seed S` | First seed (default 42); e.g. `--first-seed 45 --seeds 2` trains seeds 45 and 46 only. |
| `--skip-generate` | Reuse the existing RGL `data/` files (they must contain at least `--seeds` seeds). |
| `--noresidual-readout {mean,last}` | Readout of the NoResidual variants (default `mean`). |
| `--dry-run` | Print the commands without running them. |

Examples:

```bash
python3 run_all.py --dry-run --include-controls                 # list all commands
python3 run_all.py --projects fo_rct --seeds 3                  # one method
python3 run_all.py --projects rgl_noskip,rgl_noresidual --seeds 3 --skip-generate
python3 run_all.py --projects export,tables                     # analysis only, no training
```

The controls reuse the RGL data files written by the main RGL pipeline (`generate_data.py`), so run the main RGL
pipeline (or `generate_data.py --seeds N`) first and use `--skip-generate` afterwards. Controls write their own files and
never overwrite the main results. `export` and `tables` only use the seeds that every trained method has, so
tables and figures always compare the same seeds.

## `run_figures.py`: figures and tables

[run_figures.py](run_figures.py) regenerates all figures and tables from the **existing** results (it does not train).
It runs, in this order:

1. every `fig_layer_error.py` and `fig_spectrum.py` below the repository root except `legacy/`
   (`fo_basic/`, `fo_rct/`, `ff_residual_goodness_landscape/plotting/`); they load the trained models and write into `plots/`,
2. `plots/compare_algorithms.py` -> `plots/comparisons/*.csv`,
3. `plots/plot_comparison.py` -> table images in `plots/comparisons/tables/`,
4. `plots/fig_layer1_share.py` -> `plots/layer1_error_ratio/`,
5. `plots/fig_depth_collapse.py` -> `plots/depth_collapse/`,
6. `plots/make_summary_tables/make_summary_tables.py`, once per table of the `tables` pipeline.

Step 6 reads `plots/summary/summary.csv`, which is written by `python3 run_all.py --projects export` and is not
regenerated here, so run the export after (re-)training. A failing script does not stop the others.

```bash
python3 run_all.py --projects export     # only needed after new training results
python3 run_figures.py
```

The remaining RGL figure scripts are not part of `run_figures.py`. Run them from `ff_residual_goodness_landscape/plotting/`
(they need the `data/*.npz` from `generate_data.py`): `fig_gradient_signal.py`, `fig_softmax_target.py`,
`fig_spectrum_init.py`. They write PDFs to `plots/ff_residual_goodness_landscape/`.
`plots/thesis_numbers.py`, `plots/thesis_appendix.py` and `plots/_thesis_*.sh` only prepare numbers and files for the
thesis document; they expect the thesis folder next to this repository and are not needed to reproduce the results.

## Running a single method by hand

Run scripts from inside their project folder (paths such as `trained_models/` are relative to it). All scripts accept
`--datasets` with a comma-separated subset (e.g. `Diabetes,Airfoil`) and `--seeds N`. The training scripts default to
`--seeds 1`, the `predict.py` scripts to 5 (seeds without a trained model are skipped with a warning), so pass `--seeds`
consistently to both. `--help` lists all options (`--epochs`, `--hidden`, learning rates, ...).

```bash
# FF-Base and Adam-Base
cd fo_basic
python3 forward_once_regression_multiple.py --seeds 5 [--modes forward_once,adam_mb32] [--datasets ...]
python3 predict.py --seeds 5

# FF-RCT
cd fo_rct
python3 train.py --seeds 5
python3 predict.py --seeds 5

# FF-RGL
cd ff_residual_goodness_landscape
python3 generate_data.py --seeds 5
python3 train.py --seeds 5
python3 predict.py --seeds 5
```

Output locations (relative to the project folder):

| Project | Models | Metrics (one row per seed, plus `mean` / `std`) | Other |
|---|---|---|---|
| `fo_basic` | `trained_models/<tag>_<mode>[_s<seed>].pkl` | `results_comparison_forward/` (FF-Base), `results_comparison_adam_mb32/` (Adam-Base) | `results_plots/`, `performance/` |
| `fo_rct` | `trained_models/` | `results/<tag>_metrics_forward_once.csv` | `performance/` |
| `ff_residual_goodness_landscape` | `trained_models/` | `results/<tag>_metrics_forward_forward[_<variant>][_val].csv` | `data/`, `performance/`, `results/<tag>_training*.png` |

`<tag>` is `<Dataset>_<Target>`, e.g. `Energy_Efficiency_Heating_Load`. Errors are MAE and RMSE on the original target
scale (UJIIndoorLoc: on the training range scaled to [0, 1], see [Datasets](#datasets)).
`performance/performance_summary.csv` holds the FLOP and memory measurements (`perf_tracker.py`), recorded for the
base seed only.

UJIIndoorLoc is not part of the default dataset list of `fo_basic` (it has to be requested explicitly), whereas
`fo_rct` and RGL include it. To add it for FF-Base and Adam-Base:

```bash
cd fo_basic
python3 forward_once_regression_multiple.py --datasets UJIIndoorLoc --seeds 5
python3 predict.py --datasets UJIIndoorLoc --seeds 5
```

## RGL variants

[ff_residual_goodness_landscape/train.py](ff_residual_goodness_landscape/train.py) trains the main method by default
and the following ablations and controls through two switches. `predict.py` takes the same `--variant` / `--val-split`
flags to evaluate the matching models. Each combination writes its own files and never overwrites the main method.

| Variant | Label | What changes | `train.py` | Mode suffix of the files |
|---|---|---|---|---|
| main | FF-RGL | Residual cascade targets and input skip connections; fits on the whole 80 % training portion. | *(no flag)* | `forward_forward` |
| `--val-split` | FF-RGL-Val | Control: a validation holdout (12.5 % of the training portion) is carved out of the fit set and only reported, it selects nothing. | `--val-split` | `forward_forward_val` |
| `noresidual` | FF-RGL-NoResidual | Every layer is trained on `y` instead of the residual; output = mean of the layer readouts (`--noresidual-readout last`: final layer only). | `--variant noresidual` | `forward_forward_noresidual` |
| `noskip` | FF-RGL-NoSkip | Layers after the first only see the previous layer's output, not the raw input. | `--variant noskip` | `forward_forward_noskip` |
| `noresidual_noskip` | FF-RGL-NoResidual-NoSkip | Both ablations at once. | `--variant noresidual_noskip` | `forward_forward_noresidual_noskip` |

`--val-split` can be combined with a variant (the suffix then ends in `_val`).

By hand, from `ff_residual_goodness_landscape/` (the data files from `generate_data.py --seeds N` must exist):

```bash
python3 train.py   --seeds 5 --variant noresidual
python3 predict.py --seeds 5 --variant noresidual

python3 train.py   --seeds 5 --variant noskip
python3 predict.py --seeds 5 --variant noskip

python3 train.py   --seeds 5 --variant noresidual_noskip --noresidual-readout last
python3 predict.py --seeds 5 --variant noresidual_noskip

python3 train.py   --seeds 5 --val-split
python3 predict.py --seeds 5 --val-split
```

Through the root script: `python3 run_all.py --projects rgl_val,rgl_noresidual,rgl_noskip,rgl_noresidual_noskip --seeds 5 --skip-generate`
(or `--include-controls` for all controls plus the analysis). The summary export names the variants
`FF-RGL-Val`, `FF-RGL-NoResidual`, `FF-RGL-NoSkip` and `FF-RGL-NoResidual-NoSkip`, and the `rgl_bridge` table
compares them with FF-RGL. Other RGL options: `--hidden`, `--epochs`, `--batch`, `--lr`, `--n-bumps`, `--n-grid`,
`--sharpness`. The design is documented in [ff_residual_goodness_landscape/README.md](ff_residual_goodness_landscape/README.md)
and the docstrings of `model.py` and `train.py`.

## Evaluation protocol, seeds and output files

* Seeds are `42, 43, ...` (`--first-seed` shifts the start). Each seed retrains from scratch on its own 80/20 split
  (split, initialisation and shuffling depend on the seed). Seed 42 keeps the plain file names, all others get an
  `_s<seed>` suffix (e.g. `trained_models/Diabetes_Progress_forward_once_s43.pkl`).
  `predict.py` evaluates every model on the test split of its own seed.
* Features and targets are standardised with statistics of the training portion only. The training scripts of all methods
  use identical splits and scaling (the loaders in `fo_basic`, `fo_rct/data.py` and `ff_residual_goodness_landscape/generate_data.py`
  are copies of each other and must stay in sync).
* `plots/export_summary.py` converts the errors to the standardised scale (nRMSE, nMAE, MSE), computes per-seed and
  aggregate statistics (mean, median, IQR, std), and adds the cost columns (training GFLOPs, inference kFLOPs per sample,
  update count, peak heap, state size). The table scripts read this export rather than the raw result files.
* The mode in a file name (`forward_once`, `forward_forward`, `adam_mb32`) is a legacy naming convention and does not
  always indicate the algorithm (e.g. FF-RCT and FF-Base both use `forward_once`). The thesis labels are assigned by the
  analysis scripts.
* Models trained by an older version of a project are not compatible with the current code: retrain.

## Datasets

| # | Dataset | Targets | Source |
|---|---|---|---|
| 1 | California_Housing | MedHouseVal | scikit-learn |
| 2 | Diabetes | Progress | scikit-learn |
| 3 | Energy_Efficiency | Heating_Load, Cooling_Load (two separate models) | UCI |
| 4 | Superconductivity | Critical_Temp | UCI |
| 5 | Concrete | Compressive_Strength | UCI |
| 6 | Airfoil | Sound_Pressure | UCI |
| 7 | Wine_Quality | Quality | UCI |
| 8 | Bike_Sharing | Count | UCI |
| 9 | Auto_MPG | MPG | UCI |
| 10 | Appliances_Energy | Appliances | UCI |
| 11 | Machine_Tool_Wear | Vb | local CSV `legacy/prior_research/ff_playground/src/datasets_csv/machine_tool_wear.csv` |
| 12 | UJIIndoorLoc | Longitude, Latitude (two separate models) | local CSVs in [datasets/UJIIndoorLoc/](datasets/UJIIndoorLoc) |

UJIIndoorLoc is the exception to the random 80/20 split: `trainingData.csv` trains, `validationData.csv` is the fixed
test set, and the target is min-max scaled to [0, 1] with the training minimum and range, so its MAE / RMSE in the
result files are relative to the training range, not metres. Models trained with another UJI protocol must be retrained.

The Machine Tool Wear loader of all three active projects reads its CSV from the `legacy/` folder, so do not move it.

## Legacy projects

[legacy/](legacy) contains earlier iterations. They are **not supported** and not part of `run_all.py` or
`run_figures.py`, but the projects below still run. Start them from inside their own folder; the ones that import
`legacy.<project>...` need the repository root on `PYTHONPATH`. Their outputs go into their own (git-ignored) folders.

| Project | Description | Run (from the project folder) |
|---|---|---|
| `ff_mse` | FFR-paper FF-MSE baseline | `python3 train.py [--datasets ... --epochs N --seeds N]`, `python3 predict.py` |
| `ff_res_distance_aware_neg_sampling` | FF-MSE with residual targets and skips (precursor of FF-RCT) | same as `ff_mse` |
| `fo_local_residual_cascade` | Optimised forward-only cascade, see its [README](legacy/fo_local_residual_cascade/README.md) | `PYTHONPATH=<repo root> python3 train.py`, `PYTHONPATH=<repo root> python3 predict.py` |
| `adam_local_residual_cascade` | Backprop control of the cascade above | same as above |
| `ff_residual_goodness_landscape_opt` | Full RGL (two-hot targets, calibration, validation checkpointing), see its [README](legacy/ff_residual_goodness_landscape_opt/README.md) | `PYTHONPATH=<repo root> python3 generate_data.py`, `train.py`, `predict.py` |
| `fo_progressive_residual_regression` | FF-Base plus progressive residual regression | `PYTHONPATH=<repo root> python3 forward_progr_res_reg.py [--seeds N --modes ...]`, `python3 predict.py` |
| `prior_research/` | Earlier experiments with their own scripts and READMEs (`ff_playground`, `DML-S2R`, `FFR-DML-S2R`, `toy-example`, ...) | see the README or docstring of each folder; they need their own dependencies |

Example (repository root as `$PWD`):

```bash
cd legacy/ff_mse
python3 train.py --datasets Diabetes --epochs 20
python3 predict.py --datasets Diabetes --seeds 1

cd ../fo_local_residual_cascade
PYTHONPATH=../.. python3 train.py --datasets Diabetes --epochs 20
PYTHONPATH=../.. python3 predict.py --datasets Diabetes
```

## Known limitations

* **Adam-Base is only partly migrated to the mini-batch variant.** The current code defines Adam-Base as the
  `adam_mb32` mode of `fo_basic` (Adam, mini-batches of 32): it is the default mode of `fo_basic`, and
  `plots/compare_algorithms.py`, `plots/fig_layer1_share.py`, `plots/fig_depth_collapse.py` and the `fo_basic` figure
  scripts use it as "Adam-Base". The earlier online Adam (`--modes adam`, batch size 1) can still be trained but
  `fo_basic/predict.py` cannot evaluate it. `plots/export_summary.py`, `plots/make_summary_tables/make_summary_tables.py`
  and the `fo_basic_mb32` / `tables` pipelines of `run_all.py` still use the older naming (Adam-Base = online `adam`,
  results in `results_comparison_adam/`; Adam-Base-MB32 = `adam_mb32`). As a consequence the `fo_basic_mb32` control repeats the
  Adam-Base training of the `fo_basic` pipeline, and the Adam-Base columns and the `adam_batch` table of the summary export
  need metrics files of the online Adam that the current `predict.py` cannot produce.
* UJIIndoorLoc is not in the default dataset list of `fo_basic` (see [above](#running-a-single-method-by-hand)).
* `fo_basic` has no on-disk dataset cache and downloads data on every run.
* Trained models, result CSVs, figures and `plots/` output are git-ignored and have to be regenerated.
* The three `perf_tracker.py` files must stay identical; FLOPs and memory are recorded for the base seed only.
