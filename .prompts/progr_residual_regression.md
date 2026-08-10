# TASK: Implement Progressive Residual Regression with Input Skip Connections in NumPy Forward-Once

## Objective

Refactor the `ForwardOnceRegressor` class in `forward_once_regression_multiple.py` to use **Progressive Residual Regression (Predictive Coding)** combined with **Input Skip Connections**.

Instead of passing a global scalar error to all hidden layers and predicting $y_{true}$ solely from the final layer, each hidden layer will be equipped with its own local prediction head. Each layer will be trained locally to predict the _residual error left behind by the previous layer_, and deep layers will receive concatenated skip connections of the original input features.

---

## Mathematical & Algorithmic Formulation

### 1. Multi-Head Architecture & Skip Connections

Given input vector $x \in \mathbb{R}^{d_{in}}$, define initial normalized input $x_{norm} = \text{bias\_norm}(x)$.

For each layer $l \in \{0, 1, \dots, N_h - 1\}$:

- **Layer Input with Skip Connections:**
  - For $l = 0$: $h_{in}^{(0)} = x_{norm}$
  - For $l > 0$: $h_{in}^{(l)} = \text{bias\_norm}(\text{concatenate}([h_{acts}^{(l-1)}, \; x_{norm}]))$
- **Hidden Activations:**
  $$z^{(l)} = h_{in}^{(l)} W_l, \quad h_{acts}^{(l)} = \text{ReLU}(z^{(l)})$$
  $$h_{out\_norm}^{(l)} = \text{bias\_norm}(h_{acts}^{(l)})$$
- **Local Layer Prediction Head ($w_{out}^{(l)}, b_{out}^{(l)}$):**
  $$\hat{y}_l = w_{out}^{(l)} \cdot h_{out\_norm}^{(l)} + b_{out}^{(l)}$$

### 2. Cumulative Prediction & Local Residual Targets

- The overall network prediction is the sum of all local layer predictions:
  $$\hat{y}_{final} = \sum_{l=0}^{N_h - 1} \hat{y}_l$$

- **Target Assignment per Layer:**
  - Layer $0$ target: $y_{target}^{(0)} = y_{true}$
  - Layer $l > 0$ target: $y_{target}^{(l)} = y_{target}^{(l-1)} - \hat{y}_{l-1}$ (the remaining residual error)

- **Local Layer Error:**
  $$e_l = \hat{y}_l - y_{target}^{(l)}$$

### 3. Local Layer Weight Updates

Each layer updates its weights $W_l$ and its local prediction head $(w_{out}^{(l)}, b_{out}^{(l)})$ strictly using its own local residual error $e_l$:

1. **Local Goodness/Representation Update ($W_l$):**
   $$d_l = e_l \cdot 2.0 \cdot h_{acts}^{(l)} \odot \mathbb{I}(z^{(l)} > 0)$$
   $$\text{If } \|d_l\|_2 > \text{GRAD\_CLIP}, \quad d_l \leftarrow d_l \cdot \frac{\text{GRAD\_CLIP}}{\|d_l\|_2}$$
   $$W_l \leftarrow W_l - \text{LR\_FO} \cdot (h_{in}^{(l)} \otimes d_l)$$

2. **Local Output Head Update ($w_{out}^{(l)}, b_{out}^{(l)}$):**
   $$e_c = \text{clip}(e_l, -\text{GRAD\_CLIP}, \text{GRAD\_CLIP})$$
   $$w_{out}^{(l)} \leftarrow w_{out}^{(l)} - \text{LR\_OUT} \cdot e_c \cdot h_{out\_norm}^{(l)}$$
   $$b_{out}^{(l)} \leftarrow b_{out}^{(l)} - \text{LR\_OUT} \cdot e_c$$

---

## Implementation Instructions

1. **Refactor Initialization (`__init__`):**
   - Account for skip connections when sizing weight matrices $W_l$. Layer $l > 0$ receives $\text{size}(h_{acts}^{(l-1)}) + \text{size}(x_{norm})$ dimensions.
   - Replace single `self.w_out` and `self.b_out` with lists of local heads: `self.w_out_list` and `self.b_out_list` (one pair per hidden layer $l$).

2. **Refactor Forward & Predict (`_forward` & `predict`):**
   - Update `_forward(x)` to compute local layer predictions $\hat{y}_l$ for all layers, return the total sum $\hat{y}_{final} = \sum \hat{y}_l$, as well as lists of layer inputs, activations, pre-activations, and local predictions.

3. **Refactor Training Step (`train_sample`):**
   - Sequentially compute the residual error $e_l$ for layer $l$.
   - Update $W_l$, $w_{out}^{(l)}$, and $b_{out}^{(l)}$ immediately using $e_l$ before calculating the target for layer $l+1$.

4. **Preserve NumPy Paradigms & APIs:**
   - Do not introduce PyTorch or external ML frameworks; keep pure NumPy.
   - Maintain the existing script structure, dataset loading routines, benchmarking logic, plotting functions, and command-line arguments in `forward_once_regression_multiple.py`.

---

## Code Style & Integration Guidelines

- **Strict File Alignment:** Work directly within `forward_once_regression_multiple.py`.
- **Formatting:** Retain existing helper functions (`l2_norm`, `relu`, `bias_norm`).
- **Reproducibility:** Maintain `SEED = 42` and `np.random.default_rng(SEED)` initializations.
