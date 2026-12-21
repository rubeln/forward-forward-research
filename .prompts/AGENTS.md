# Workspace Instructions

This repo is part of a thesis on **improving Hinton's Forward-Forward (FF) algorithm**. Each top-level project is one step in a chain of ablations that compares forward-only/local learning against backprop (Adam) baselines on small tabular regression benchmarks.

## Research Context

- **Problem hypothesis:** FF-style (local, greedy, layer-wise) training suffers from **dimensional collapse** (a layer spends its units on a few directions) and a **lazy-depth problem** (deep layers add nothing, so every layer repeats layer 0).
- **Proposed fix:** force later layers to stay relevant by giving each layer a **residual target**, the part of `y` the shallower layers have not explained yet. Input **skip connections** give every layer the raw `x` again. Residual targets and skip connections appear in `ff_res_distance_aware_neg_sampling` and `ff_residual_goodness_landscape` (and in the `fo_*` / `adam_*` cascades moved to `legacy/`).
- **Two algorithm families**, built in increasingly optimized variants:
  - `ff_*` is real Forward-Forward: a goodness function, positive vs. negative data, and strictly local updates.
  - `fo_*` is "forward-once": a single forward sweep, a local prediction head per layer, and a stop-gradient at every layer boundary.
- **Baselines:** `fo_basic` (plain forward-once, no residual cascade) and its Adam mode (the backprop control). Only the Adam mode is used in the figures and comparison tables. The more optimized `fo_*` / `adam_*` residual cascades have been moved to `legacy/` (see below).
- The code itself must stay faithful to the algorithm in its docstring: no gradient may cross a layer boundary in `ff_*` and `fo_*` projects. Adam variants are the only place where backprop is allowed.

## Project Map

Active projects (top level). Read the module docstring in each before changing it, because they document the algorithm and design decisions.

| Project | Family | What it is |
|---|---|---|
| `fo_basic` | fo | Baseline. Forward-once regressor with one global error and a single output head, plus an Adam mode (`--modes forward_once,adam`). Also `fig_spectrum.py`, which plots the covariance spectrum per layer to show dimensional collapse. |
| `ff_mse` | ff (paper naming) | "FF-MSE" / "FF-Baseline" of the FFR paper (arXiv:2606.03927, start of section 4.1): the naive FF-to-regression adaptation. Each layer is trained greedily on its own MSE `(mean(h) - y)^2` (no negatives, no competition) on the target rescaled to [0, 1] as in the paper, followed by group-wise (default) or batch normalisation (`--norm`); the group goodness of all layers (`K = 16/32/64`, capped at width/2) is concatenated and a linear head is fitted on the frozen features. `predict` maps back to the standardised scale. Datasets are downloaded and cached in its own `data_cache/` (not shared with RGL). It is the control for the competitive/contrastive objectives of the other `ff_*` projects. Files: `model.py`, `data.py` (loaders + protocol, no data-generation step), `train.py`, `predict.py`. |
| `ff_distance_aware_neg_sampling` | ff | First real FF regressor. The label is concatenated to `x`. Negatives are `y ± Δ`. Loss is a threshold-based goodness loss with θ and `G = sum(h²)`. The readout is one closed-form Ridge head over all layers. |
| `ff_res_distance_aware_neg_sampling` | ff | Same as above plus input skip connections and a progressive residual readout (one Ridge head per layer fitted on the remaining residual). Theory write-up in `docs/training_explained.tex`. |
| `ff_residual_goodness_landscape` | ff | "Residual Goodness Landscape" (RGL), the simplified version; the full `_opt` version (two-hot targets, bias, cosine LR, weight decay, gradient clipping, range padding, calibration, validation checkpointing) is in `legacy/`. Each layer scores a grid of candidate residual values with a bump-coded candidate, goodness `mean(h²)`, softmax-contrastive loss over the grid, and a goodness-weighted-mean readout. |

Other directories:

- `legacy/` holds projects that are no longer part of the active set. Leave it alone unless the user explicitly asks. It contains:
  - Former top-level projects, moved here as they were: `fo_progressive_residual_regression` (`fo_basic` plus progressive residual regression and skip connections, spec `.prompts/regression/progr_residual_regression.md`), `fo_local_residual_cascade` (most optimized forward-only model, `LocalResidualCascade`, see its `README.md`), `adam_local_residual_cascade` (backprop control for it, `AdamResidualCascade`; the two were kept in sync) and `ff_residual_goodness_landscape_opt` (the full RGL, `ResidualGoodnessFF`, see its `README.md`). The root scripts no longer cover them.
  - `prior_research/` with earlier iterations (`ff_playground`, `DML-S2R`, `FFR-DML-S2R`, `toy-example`, `fo_basic_optimized`, `ff_continuous_target_encodings`, `ff_depth_wise_neg_curriculum`, `ff_score_matching_n_density_gradient`, `ff_progressive_residual_regression`, `local_progressive_residual_regression`).
  - The old README/config workflow (`createPairs.py` -> `main.py` -> `predict.py` with `config.yml`) does not apply to the active projects.
- `.prompts/` holds the design specs and task prompts that produced the projects (`.prompts/regression/*.md`, `.prompts/plotting.md`). Several describe ideas that were only prototyped in `legacy/` (HSIC, score matching, depth-wise negative curriculum, dynamic goodness margin, continuous target encodings). Check here for the intent of a project before changing its behaviour.
- `plots/` holds thesis figures (PDF) and comparison tables. It is gitignored.
- `~/ff-venv/` is the shared virtualenv.

## Common Project Layout and Conventions

- **Everything in the active projects is pure NumPy.** The only third-party imports are `numpy`, `pandas`, `scikit-learn`, `matplotlib`. Do not introduce PyTorch or other ML frameworks unless the user asks. (`requirements.txt` at the root lists torch and geo packages left over from `legacy/`.)
- **Run every script from its own project directory.** Paths (`data/`, `trained_models/`, `results*/`, `performance/`) are relative to the cwd.
- **Pipeline per project:** (generate data) -> train -> predict.
  - `fo_basic`: `forward_once_regression_multiple.py` (trains the `forward_once` and `adam` modes) -> `predict.py`. No separate data script; datasets are loaded in-process.
  - `ff_distance_aware_*`: `1_generate_ff_data.py` -> `2_train_ff_regression.py` -> `3_predict.py`.
  - `ff_residual_goodness_landscape`: `generate_data.py` -> `train.py` -> `predict.py`.
  - `ff_mse`: `train.py` -> `predict.py` (like `fo_basic`, datasets are loaded and split in-process by `data.py`; no validation split, final-epoch weights are used).
- **CLI:** the scripts take `--datasets Diabetes,Airfoil` (comma-separated subset), `train.py` also takes `--epochs`, `--lr`, `--batch`, `--hidden 64,32,16` and similar, and `predict.py` takes `--runs`. Use `--datasets` with a small dataset (Diabetes, Airfoil, Concrete) for smoke tests.
- **Datasets** (the same 9 everywhere): California_Housing, Diabetes, Energy_Efficiency (2 targets, so 2 separate models), Superconductivity, Concrete, Airfoil, Wine_Quality, Bike_Sharing, Auto_MPG. They are fetched from sklearn/UCI and cached in `data_cache/*.npz`. Names are tagged as `<Dataset>_<Target>`.
- **Shared evaluation protocol. Keep it identical across projects, because results are compared against each other:**
  - `SEED = 42`, seeded 80/20 split, feature and target standardization fit on the training portion.
  - Models that select checkpoints or cascade depth use a **validation split carved out of the training portion** (`VAL_FRACTION = 0.125`, about 10% of the data). The test split must stay untouched during model selection.
  - `predict.py` re-splits with seed `SEED + run` for `N_RUNS = 5` runs and reports MAE/RMSE after de-normalizing to the original target scale. It writes a CSV with one row per run plus a `mean` row.
  - Default architecture is hidden `(64, 32, 16)` (`fo_basic` uses `72, 40, 24`).
  - **UJIIndoorLoc is the exception** (kept identical in `fo_basic` and the three `ff_*` projects): `trainingData.csv` trains, `validationData.csv` is the fixed test set (`uji_test()`), features are standardized on the training data and the target is **min-max scaled to [0, 1]** with the training minimum and range. Its MAE/RMSE in the results CSVs are on that [0, 1] scale (error / training range, not metres) so they can be compared with the FFR paper (arXiv:2606.03927, Table 2); all other datasets stay on the original target scale. Note that the FFR paper seems to use all 21,048 samples (train + validation) with a random 80/20 split, which is an easier task than the official split. Models trained under another UJI protocol (other split or target scaling) must be retrained, otherwise `predict.py` silently reports garbage.
- **Output file naming:** `trained_models/<tag>_<mode>.pkl`, `results*/<tag>_metrics_<mode>.csv`, `performance/performance_summary.csv` plus `performance/<tag>_<mode>.json`.
  - Results dir: `results_comparison_forward/` or `results_comparison_adam/` for the `fo_basic` (forward and Adam modes), and `results/` for the `ff_*` projects.
  - **The mode suffix in a filename is not a reliable indicator of the algorithm family.** `compare_algorithms.py` accepts either `forward_forward` or `forward_once`. `ff_residual_goodness_landscape/predict.py` writes `*_metrics_forward_once.csv` for a forward_forward model. Do not "fix" these without also updating `compare_algorithms.py`.
- **`perf_tracker.py` is a self-contained file kept byte-identical in every project.** It counts FLOPs by running one update or inference on deep copies with a `CountedArray` wrapper, and tracks memory with `tracemalloc`. If you change it, copy it to all 5 projects (`fo_basic`, `ff_mse`, `ff_distance_aware_neg_sampling`, `ff_res_distance_aware_neg_sampling`, `ff_residual_goodness_landscape`). New models must be written with plain NumPy operations so that the counter sees them.
- Each `train.py` writes `performance/` and optional diagnostic PNGs (`results*/<tag>_training.png`). `*.png`, `results*/`, `trained_models/`, `data/`, `data_cache/`, `performance/`, and `plots/` are gitignored, so generated artifacts do not show up as changes.
- Code style: a module docstring that explains the algorithm and why design decisions were made, `from __future__ import annotations`, constants at the top of the file, and `argparse` defaults taken from those constants. The `train.py` scripts also keep per-layer training loops. Do not collapse the dataset/target loop or the greedy layer-wise structure.

## Root-Level Tooling

- [compare_algorithms.py](compare_algorithms.py) reads each project's results and `performance/` and writes `comparison_error.csv` (MAE/RMSE), `comparison_flops.csv` and `comparison_memory.csv` into `comparisons/` (default `--out-dir`). Columns are `<project>_<forward|adam>`. The column order is hard-coded in `PROJECT_ORDER`, and projects not listed in it come last.
- [plot_comparison.py](plot_comparison.py) renders those CSVs as table PNGs. It reads `comparisons/` and writes to `comparisons/tables/`. The checked-in copies under `plots/` were moved there by hand.
- [run_all.py](run_all.py) runs generate -> train -> predict for each project (`--projects a,b`, `--skip-generate`, `--dry-run`, `--seeds N`). `PIPELINES` lists the five active projects (everything else lives in `legacy/`). Update `PIPELINES` there when adding or moving a project.
- **Multi-seed runs:** `run_all.py --seeds N` (default 5) passes `--seeds N` to every generate/train/predict script. Seeds are `SEED + i` for `i < N` (`SEED = 42`); each seed retrains from scratch on its own 80/20 split (seed-dependent split, initialisation and shuffling). Seed 42 keeps the legacy file names; other seeds add an `_s<seed>` suffix (`trained_models/<tag>_<mode>_s43.pkl`, `data/<tag>_ff_s43.npz`, `<tag>_mse_s43.png`, ...). `predict.py` evaluates each model on the test split of its own seed and writes one row per seed plus `mean` and `std` rows to the usual `*_metrics_<mode>.csv` (`compare_algorithms.py` still reads the `mean` row). `performance/` (FLOPs, memory) is only recorded for the base seed. The training scripts default to `--seeds 1` (legacy behaviour), `predict.py` to 5 (missing seeds are skipped with a warning).
- When adding a new project: add it to `run_all.py`, `compare_algorithms.py` (`PROJECT_ORDER`), copy `perf_tracker.py`, follow the layout and evaluation protocol above, and give it a README or a module docstring.

## Thesis Figures

- Figure scripts of `ff_residual_goodness_landscape` live in its `plotting/` folder (`fig_gradient_signal.py`, `fig_softmax_onehot.py`, `fig_spectrum.py`, `fig_layer_error.py`, shared helpers in `plotting/common.py`). `fo_basic` (Adam checkpoints only; the forward-once models are not plotted), `ff_distance_aware_neg_sampling` and `ff_res_distance_aware_neg_sampling` have `fig_spectrum.py` and `fig_layer_error.py` next to their code. The spectrum scripts print effective rank in the same format so they can be compared; the layer-error scripts load trained checkpoints (no training) and write `plots/layer_error_<project>/summary.csv`.
- Root-level figure scripts: [run_figures.py](run_figures.py) runs every `fig_layer_error.py` and `fig_spectrum.py` (skipping `legacy/`) and then [fig_layer1_share.py](fig_layer1_share.py), which reads the `layer_error_*/summary.csv` files and writes `plots/layer1_error_ratio/`. [fig_depth_collapse.py](fig_depth_collapse.py) combines those ratios with the spectrum summaries into `plots/depth_collapse/` (run it separately). The method lists in `fig_layer1_share.py` (`METHODS`), `fig_depth_collapse.py` (`SPECTRA`, `RATIO_ORDER`) and `plot_comparison.py` (`PROJECT_LABELS`, only these columns are drawn) are hard-coded; update them when adding or moving a project. Method labels are `Adam-Base` (the Adam mode of `fo_basic`), `FF-MSE` (`ff_mse`; replaces `FF-Base` = `ff_distance_aware_neg_sampling` in `compare_algorithms.py`, `plot_comparison.py`, `fig_layer1_share.py` and `fig_depth_collapse.py`; `ff_mse` has `fig_layer_error.py` / `fig_spectrum.py` (Ridge probes on each layer, output = the head; same formats as the probe and spectrum summaries above)), `FF-ResDA` (`ff_res_distance_aware_neg_sampling`) and `FF-RGL`.
- Run the `plotting/` scripts from inside `plotting/` (they need the `data/*.npz` from `generate_data.py`). They write vector PDFs to `../plots/`.
- Figure rules (see `.prompts/plotting.md`): Matplotlib, 6.3 in wide, serif font, 9-10 pt, colorblind-safe colors, light grid, **no title** (the LaTeX caption is used), fixed seed. **Figure and logging code must not change model or training logic.** Any hooks must be optional and off by default.

## Codebase Pitfalls

- **Stale artifacts:** models trained with an older version of `ff_residual_goodness_landscape` are not compatible with the current readout. Retrain them. Models of the full `_opt` version (now in `legacy/`) and the simplified version are also not interchangeable.
- `ff_*` models should be compared against the `fo_basic` Adam baseline only if they use the same split, standardization and seeds. Do not change the shared protocol in just one project.
- In RGL, the candidate value is **bump-coded** (a population code of Gaussians) rather than a scalar input channel. A scalar label is drowned out by the features, and `sum(relu(.)²)` is convex in it, so goodness could never peak at the true value. Do not simplify this back to a single scalar.
- The `.venv` in the workspace has a broken `torch`/`scipy` install (missing `_ctypes`), and the active projects don't need torch. If a script fails on `scipy`/`sklearn` imports inside the `.venv`, use system `python3.12`. Some figure scripts are documented as `../.venv/bin/python <script>.py`, so keep that in mind when giving run commands.
- There is **no automated test harness.** Validate a change by running the relevant project on a small subset (for example `python3 train.py --datasets Diabetes --epochs 20`, then `python3 predict.py --datasets Diabetes --runs 2`) and checking the printed metrics and the CSV.
- The Machine_Tool_Wear CSV is read from `legacy/prior_research/ff_playground/src/datasets_csv/` by the loaders of `fo_basic` and the `ff_*` projects. Moving that folder breaks those loaders (and every figure script that imports them).
- Long full runs (all 9 datasets, 100-200 epochs per layer) take a long time. Prefer a narrow slice, and do not start them in the foreground without telling the user.
- The workspace lives on a WSL share. Recursive `grep`/`find` over `.venv/` is very slow, so exclude it and `legacy/` unless needed.

## Useful Entry Points

- [ff_residual_goodness_landscape/model.py](ff_residual_goodness_landscape/model.py) is the RGL model (`ResidualGoodnessFF`) and [ff_residual_goodness_landscape/train.py](ff_residual_goodness_landscape/train.py) its greedy layer-wise training.
- [fo_basic/forward_once_regression_multiple.py](fo_basic/forward_once_regression_multiple.py) is the baseline and the reference for dataset loaders and scaling.
- [compare_algorithms.py](compare_algorithms.py) builds the cross-project comparison tables.
- Specs: [.prompts/regression/](.prompts/regression/) and [.prompts/plotting.md](.prompts/plotting.md).
- READMEs: [ff_residual_goodness_landscape/README.md](ff_residual_goodness_landscape/README.md), plus `legacy/fo_local_residual_cascade/README.md` and `legacy/ff_residual_goodness_landscape_opt/README.md` for the moved projects. Link to them for details instead of duplicating them.
