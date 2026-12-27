# Task: Implement Minimal Extra Experimental Controls

## Objective
Add targeted experimental controls to neutralize the main comparison confounds between `Adam-Base`, `FF-RCT`, and `RGL` without rewriting the entire benchmark suite.

## Required Implementations

### 1. Mini-batch `Adam-Base` (`B=32`)
* **Purpose:** Determine whether the severe outlier seeds observed in online `Adam-Base` (e.g., `nRMSE = 0.47` on Machine Tool Wear, `1.02` on UJIIndoorLoc latitude) are artifacts of batch size `1`.
* **Changes:**
  * Add a config/flag or variant `adam_base_mb32` using `batch_size = 32` while keeping architecture (`64-32-16`), `epochs = 200`, learning rate (`1e-3`), and loss identical to `Adam-Base`.
  * Run across the same 3 seeds (`42, 43, 44`) and log per-seed `nRMSE`, `nMAE`, and `MSE` alongside mean, median, and IQR.

### 2. Matched Fit Set Check for `RGL` (No Validation Holdout)
* **Purpose:** Eliminate the sample-count disadvantage on small datasets (e.g., Diabetes Progression, where `RGL` only fits on 310 samples vs. 354 for `Adam-Base`/`FF-RCT`).
* **Changes:**
  * Add a config/flag `use_val_split=False` for `RGL` so that it trains on the entire 80% training portion (`fit_set = train_portion`), matching `Adam-Base`, `FF-Base`, and `FF-RCT`.
  * Since the validation set is currently only used for logging and does not influence early stopping or hyperparameter selection, disable validation-loss logging when `use_val_split=False`.
  * Prioritize running this on small datasets (`Diabetes`, `Auto MPG`, `Energy Efficiency`, `Concrete`).

### 3. `RGL` Bridge Ablations (3–4 Contrasting Datasets)
* **Purpose:** Isolate whether `RGL`'s performance gains stem from **residual cascade targets** and **input skip connections** versus candidate-grid cross-entropy, population coding, and mini-batch Adam.
* **Target Datasets:**
  * Smooth/deterministic: `Energy Efficiency (heating)`, `Concrete`
  * Medium/mixed: `California Housing`
  * Noise-dominated: `Diabetes`
* **Variants to implement:**
  1. **`RGL-NoResidual`:** Every layer `l` is trained directly on the original target `t^(l) = y` instead of the residual `t^(l) = t^(l-1) - r^(l-1)`. Keep the same candidate grid construction (computed from `y`), population coding (`K=16`), `M=41`, LayerNorm, and `B=32` Adam (`3e-3`). Use either the final layer's readout `r^(L)` or the mean of layer readouts (document clearly which readout is used).
  2. **`RGL-NoSkip`:** For layers `l > 1`, set the layer context to `u^(l) = h^(l-1)` only, removing the concatenated raw input `x`. Keep residual cascade targets active.

### 4. Budget-Aware Logging & Export
* **Purpose:** Pair predictive accuracy directly with computational cost so `RGL`'s ~25× inference overhead is transparent.
* **Changes:**
  * Export a unified summary CSV/JSON containing for each method and variant:
    * Per-seed `nRMSE`, `nMAE`, `MSE`
    * Aggregated `mean`, `median`, `IQR`
    * `train_GFLOPs`, `inference_kFLOPs_per_sample`, `update_count`, `peak_heap_MiB`, `state_KiB`
    * Optional: `wall_clock_seconds` (if measured on the same hardware with fixed threading)
  * Ensure all table-generation scripts read directly from this exported file to prevent transposed columns or mis-bolded winners.

## Verification Checklist
- [ ] All runs preserve exact seed splits and target standardization from the original pipeline.
- [ ] `RGL-NoResidual` and `RGL-NoSkip` run cleanly without shape mismatches (`d^(l)` adapts automatically when `x` is omitted from `u^(l)`).
- [ ] Output tables report both mean and median/IQR across seeds.
- [ ] No hardcoded overrides exist for `Adam-Base` vs. `RGL` metrics.