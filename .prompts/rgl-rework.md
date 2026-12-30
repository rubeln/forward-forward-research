# Direct Training Fixes for Chapter 3 (Goodness Landscape / RGL-Core)

Implement the following changes directly in the codebase to fix the mathematical and engineering flaws identified in Chapter 3. Do **not** add backward-compatibility flags or toggle options—replace the old behavior directly.

---

## 1. Fix Candidate-Free Representation Mismatch (Section 3.2.4)

**Problem:** During training, the population code $\varphi^{(l)}(v)$ is never zero (its components sum to $\approx 1.9$), so it acts as a learned offset inside $W_{\text{cand}}^{(l)}$. Computing the handed-over representation as:
$$h^{(l)} = \text{LN}(\text{ReLU}(W_{\text{ctx}}^{(l)} u^{(l)}))$$
forces layer $l+1$ to consume an out-of-distribution activation that layer $l$ was never trained on.

**Required Change:**
1. Add an explicit, learnable bias vector $b^{(l)} \in \mathbb{R}^{n^{(l)}}$ to every layer's pre-activation so the offset is decoupled from $W_{\text{cand}}^{(l)}$:
   $$z^{(l)}(x, v) = W_{\text{ctx}}^{(l)} u^{(l)} + W_{\text{cand}}^{(l)} \varphi^{(l)}(v) + b^{(l)}$$
2. Replace the candidate-free hand-over with the probability-weighted expected activation over the candidate grid (using stop-gradient on $h^{(l)}$ before passing it to layer $l+1$):
   $$\bar{a}^{(l)} = \sum_{m=1}^{M} p_{m}^{(l)}(x) \, \text{ReLU}(z^{(l)}(x, v_m^{(l)}))$$
   $$h^{(l)} = \text{LN}(\text{stop\_grad}(\bar{a}^{(l)}))$$
   This guarantees that $h^{(l)}$ is formed strictly from in-distribution activities seen during training.

---

## 2. Adaptive Candidate Range for Small Datasets (Section 3.1.2)

**Problem:** The fixed quantile level $\alpha_0 = 0.001$ breaks on small datasets ($n_{\text{fit}} \le 1000$). For example, on Diabetes Progression ($n_{\text{fit}} = 354$), $Q_{0.001}$ sits between the two most extreme values, allowing a single outlier to stretch the entire candidate grid and destroy resolution.

**Required Change:**
Replace the hardcoded $\alpha_0 = 0.001$ in `fit_candidate_range` with an adaptive quantile floor so that outliers cannot dominate small fit sets:
```python
alpha_0 = max(0.001, 2.0 / n_fit)
v_min = np.quantile(t_fit, alpha_0)
v_max = np.quantile(t_fit, 1.0 - alpha_0)
```
Ensure `v_max > v_min` with a small numerical safeguard (`if v_max <= v_min: v_max = v_min + 1e-6`).

---

## 3. Replace One-Hot Targets with HL-Gauss Soft Ordinal Targets (Section 3.1.3)

**Problem:** One-hot nearest-grid assignment introduces rounding error up to $\Delta^{(l)}/2$ and gives the cross-entropy loss zero gradient awareness of ordinal distance between wrong candidates.

**Required Change:**
Replace the one-hot target vector $\varpi^{(l)}(t^{(l)})$ directly with **HL-Gauss** (Histogram Loss with Gaussian targets) integrated over the candidate bin edges:
1. Define bin edges around the $M$ equidistant grid points $v_1^{(l)}, \dots, v_M^{(l)}$ with spacing $\Delta^{(l)}$:
   $$e_m = v_m^{(l)} - \frac{\Delta^{(l)}}{2}, \quad e_{M+1} = v_M^{(l)} + \frac{\Delta^{(l)}}{2}$$
2. Set the target Gaussian width to $\sigma_g = 0.75 \, \Delta^{(l)}$ (matching the overlapping neighborhood scale).
3. For each restricted target $\tilde{t}_i^{(l)} = \text{clip}(t_i^{(l)}, v_{\min}^{(l)}, v_{\max}^{(l)})$, compute the unnormalized probability mass per bin using the standard normal CDF $\Phi$:
   $$\tilde{\varpi}_{i,m}^{(l)} = \Phi\left(\frac{e_{m+1} - \tilde{t}_i^{(l)}}{\sigma_g}\right) - \Phi\left(\frac{e_m - \tilde{t}_i^{(l)}}{\sigma_g}\right)$$
4. Normalize across the $M$ bins so the target distribution sums to $1$:
   $$\varpi_{i,m}^{(l)} = \frac{\tilde{\varpi}_{i,m}^{(l)}}{\sum_{m'=1}^{M} \tilde{\varpi}_{i,m'}^{(l)}}$$
5. Keep the exact same softmax cross-entropy loss $\mathcal{L}^{(l)} = -\frac{1}{B} \sum_{i=1}^B \sum_{m=1}^M \varpi_{i,m}^{(l)} \log p_{i,m}^{(l)}$ and gradient formula $\delta_{i,m}^{(l)} = \chi (p_{i,m}^{(l)} - \varpi_{i,m}^{(l)}) \frac{2}{n^{(l)}} a_{i,m}^{(l)}$.

---

## 4. Fix Mini-Batch Dropping and Training Dynamics (Section 3.3.4)

**Problem:**
- Dropping the incomplete final mini-batch wastes a noticeable fraction of samples per epoch on small datasets (e.g., Diabetes, Auto MPG, Energy Efficiency).
- A constant learning rate ($\eta = 3 \cdot 10^{-3}$) with no gradient clipping or decay causes oscillation in late epochs without a validation split.

**Required Change:**
1. **Do not drop the last mini-batch.** Process all $\lceil n_{\text{fit}} / B \rceil$ mini-batches per epoch and compute the batch loss mean using the actual batch size $B_{\text{curr}}$ of each batch.
2. **Add a cosine learning rate decay schedule** from $\eta_{\max} = 3 \cdot 10^{-3}$ down to $\eta_{\min} = 10^{-4}$ over the fixed $E$ epochs:
   $$\eta(e) = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{\pi e}{E}\right)\right)$$
3. **Apply global-norm gradient clipping per layer** (e.g., `max_norm = 5.0`) before the Adam update step to stabilize early contrastive gradients.

---

## Summary Checklist for the Agent
- [ ] Add learnable bias $b^{(l)}$ to every layer and switch $h^{(l)}$ to $\text{LN}(\text{stop\_grad}(\sum_m p_m^{(l)} a_m^{(l)}))$.
- [ ] Update quantile range fitting to `alpha_0 = max(0.001, 2.0 / n_fit)`.
- [ ] Replace one-hot targets $\varpi^{(l)}$ with normalized HL-Gauss soft targets ($\sigma_g = 0.75 \Delta^{(l)}$).
- [ ] Stop dropping the final incomplete mini-batch; use actual batch size $B_{\text{curr}}$.
- [ ] Add cosine LR decay ($\eta_{\max}=3\cdot 10^{-3} \to \eta_{\min}=10^{-4}$) and per-layer gradient norm clipping (`max_norm=5.0`).