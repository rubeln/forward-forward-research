# TASK: Implement Forward-Forward Regression with Advanced Depth-Wise Negative Curriculum

## Objective

Refactor the existing Forward-Forward (FF) regression codebase to implement an "Advanced Depth-Wise Negative Curriculum." This method combines a progressive depth-wise noise curriculum with three structural enhancements: **Input Skip Connections**, **Distance-Proportional Soft Margins**, and **Cumulative Multi-Resolution Negatives**. Deeper layers will receive multi-scale negative targets that zoom in closer to the true target, while retaining access to raw input features and utilizing distance-aware soft loss margins to avoid goodness collapse.

## Mathematical Formulation

1. **Input Skip Connections (Feature Bottleneck Fix):**
   To prevent lower layers from discarding fine-grained input details needed by deeper layers, concatenate the raw input features $x \in \mathbb{R}^{d_x}$ at every depth:
   $$z_{in}^{(l)} = [z^{(l-1)}, x, y] \quad \text{where } z^{(0)} = \emptyset \text{ and } z^{(l-1)} \text{ is the normalized output of layer } l-1$$

2. **Cumulative Multi-Resolution Negatives (Catastrophic Forgetting Fix):**
   Define a strictly decreasing sequence of noise scales across layers: $\sigma_1 > \sigma_2 > \dots > \sigma_L$ (e.g., $[5.0, 1.0, 0.1]$).
   When training layer $l$, generate a set of $l$ negative targets sampled from all noise scales up to depth $l$:
   $$\mathcal{Y}_{neg}^{(l)} = \left\{ y_{neg}^{(k)} = y_{true} + \epsilon_k \;\;\Big|\;\; \epsilon_k \sim \mathcal{N}(0, \sigma_k^2), \; k \in \{1, \dots, l\} \right\}$$

3. **Distance-Proportional Soft Margins (Goodness Collapse Fix):**
   Instead of forcing a static threshold $\theta$ across all negative samples regardless of distance, scale the target goodness threshold dynamically based on the error magnitude $|\epsilon_k| = |y_{true} - y_{neg}^{(k)}|$:
   - **Positive Loss:**
     $$\mathcal{L}_{pos} = \log\left(1 + e^{-\gamma (G_l(z_{pos}) - \theta_{pos})}\right)$$
   - **Distance-Aware Negative Loss (per negative scale $k \le l$):**
     $$\mathcal{L}_{neg}^{(k)} = \log\left(1 + e^{\gamma (G_l(z_{neg}^{(k)}) - (\theta_{pos} - \alpha |\epsilon_k|))}\right)$$
     where $\alpha > 0$ is a scale factor controlling the steepness of the continuous energy bowl.
   - **Total Layer Loss:**
     $$\mathcal{L}_l = \mathcal{L}_{pos} + \frac{1}{l} \sum_{k=1}^l \mathcal{L}_{neg}^{(k)}$$

## Implementation Instructions

1. **Configuration Setup:** Update configuration settings to accept a list of noise scales `noise_scales = [5.0, 1.0, 0.1, ...]` and hyperparameters for $\gamma$, $\theta_{pos}$, and the soft margin slope $\alpha$.
2. **Layer Architecture (Skip Connections):** Update the FF layer module `forward` method to accept the original input tensor $x$ alongside the previous layer's normalized state $z^{(l-1)}$ and target $y$, concatenating them into $[z^{(l-1)}, x, y]$.
3. **Training Loop (Cumulative Negatives & Soft Margins):**
   - Inside the layer iteration loop for layer $l$, sample $l$ distinct negative target perturbations using scales $\sigma_1, \dots, \sigma_l$.
   - Compute forward passes and goodness scores $G_l$ for $z_{pos}$ and each $z_{neg}^{(k)}$.
   - Compute the distance-proportional soft margin loss using $|\epsilon_k|$ for each negative sample and optimize local layer weights $W_l, b_l$.
4. **Inference / Prediction:** Update the test-time evaluation loop (grid search over candidate targets $y_k$) to pass the original $x$ along with candidates through the modified skip-connection layer passes, accumulating goodness across all layers:
   $$\hat{y} = \arg\max_{y_k} \sum_{l=1}^L G_l(x_{test}, z^{(l-1)}, y_k)$$

## Code Style & Integration Guidelines

- **Strict Adherence to Existing Code:** Use the existing Forward-Forward regression codebase in the workspace as your primary structural and stylistic reference.
- Maintain consistency with existing variable naming conventions, PyTorch paradigms, module structures, and data loading routines.
- Maintain modular design so that datasets (such as California Housing) can be swapped seamlessly without altering network logic.
