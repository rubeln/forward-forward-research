Context:
In my Forward-Forward regression codebase (candidate-grid contrastive scoring / RGL-Core and RGL), I want to fix only the obvious implementation/engineering issues in the target-encoding and loss/metric code without adding any extra ablation experiments or comparison tables that would require expanding the thesis text.

Task:
1. Audit the target-encoding, loss, and evaluation/metric code for correctness bugs:
   - Ensure target-to-grid mapping uses the exact grid spacing Delta = (v_max - v_min) / (M - 1), handles clipping to [v_min, v_max] safely (including edge/degenerate cases like v_max == v_min or zero-variance targets), and produces valid normalized probability distributions (non-negative, summing to 1.0 within floating-point tolerance).
   - Verify the cross-entropy loss and gradient computation do not assume integer/one-hot indices in a way that breaks soft or non-integer targets (e.g., check for silent `argmax` or index-truncation bugs), and guard against NaN/Inf/log(0) in softmax and log-probabilities.
   - Audit metric/logging calculations so nRMSE >= nMAE holds wherever expected, seed/split aggregation is consistent, and no test-split statistics leak into standardization or quantiles.
2. Fix only confirmed bugs and numerical edge cases; do not introduce new experimental sweeps, multi-encoding benchmarks, or extra reporting scripts.