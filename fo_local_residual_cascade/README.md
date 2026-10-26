Kept: forward-only, strictly local updates (no gradient crosses a layer boundary), input skip connections into every layer, and residual-target prediction per layer.

Changed:

- Correct local credit assignment. The old rule d = e * 2 * h * relu' substituted the activation for the head weights, so every unit was always pushed the same way. Now dL/ds = e · vᵀ, so a negative head weight inverts the update of that unit — exactly the gradient-ascent-style behaviour you asked for.
- Anti-collapse regulariser (your core problem): a variance hinge + off-diagonal covariance penalty on each layer's own mini-batch activations, so a layer cannot spend all units on one direction. It is capped at reg_cap×the local task-gradient norm, otherwise it takes over once the local error gets small.
- LayerNorm (with its exact local VJP) instead of L2-normalise-plus-bias-neuron; leaky ReLU so units can't die.
- Vectorised mini-batches + local Adam per layer (Adam here is just a per-parameter step rule on a local gradient), cosine LR decay, decoupled weight decay specified per epoch (scaled by steps/epoch — without this, large datasets were decayed ~400× harder and collapsed to a single useful layer).
- Validation-selected cascade depth: training carves a validation split out of the training portion (test stays untouched for model selection) and keeps only the cascade prefix that actually helps.
- Dataset loaders cache to data_cache/*.npz; Adam backprop mode removed.

## Performance tracking

`train.py` records FLOPs and memory footprint per dataset/target via `perf_tracker.py` and writes them to `performance/` (`performance_summary.csv` plus one `<Dataset>_<Target>_forward_once.json` with the per-epoch cumulative FLOPs). FLOPs are measured by running one update / one inference on deep copies of the model with FLOP-counting arrays (matmul = 2·k per output, other arithmetic = 1 per element) and multiplying by how often it ran; `flops_train` are the weight updates, `flops_eval` the per-epoch train/val/test evaluation and depth selection. Memory columns: parameter / optimiser-state / buffer bytes, peak heap of one update and of one inference call (`tracemalloc`), process RSS. Not counted: RNG, indexing/copies, Python overhead.