# TASK: Implement Forward-Forward Progressive Residual Regression

## Objective

Implement a Progressive Residual Regression architecture using the Forward-Forward (FF) algorithm. In this approach, deeper layers do not predict the raw target $y$. Instead, each layer predicts a scalar value, and the subsequent layer receives the _residual error_ of the previous layer as its new target. This forces deep layers to act as fine-tuners for previous mistakes.

## Mathematical Formulation

1. **Initial State:**
   The initial target is the raw scalar: $r_0 = y_{true}$.
2. **Layer-wise Forward Pass:**
   For each layer $l$:
   - The input is the concatenation of the previous state and the current residual target: $[z^{(l-1)}, r_{l-1}]$.
   - Compute hidden activations: $h_l = \text{ReLU}(W_l [z^{(l-1)}, r_{l-1}] + b_l)$.
3. **Local Scalar Prediction:**
   Attach a lightweight, auxiliary linear output to each layer's activations to map them to a 1D scalar:
   $\hat{y}_l = W_{out}^{(l)} h_l$
4. **Residual Update:**
   Calculate the residual error to be passed as the target to the next layer:
   $r_l = r_{l-1} - \hat{y}_l$
5. **Training Objective:**
   - Train the standard FF Goodness loss (maximize $G$ for $r_{l-1}$, minimize $G$ for a fake residual $r_{fake}$).
   - _Simultaneously_, train the auxiliary weights $W_{out}^{(l)}$ using local Mean Squared Error: $\text{MSE}(\hat{y}_l, r_{l-1})$.
6. **Inference (Test Time):**
   The final network prediction is the sum of all local layer predictions:
   $\hat{y}_{final} = \sum_{l=1}^L \hat{y}_l$

## Implementation Instructions

1. Extend the PyTorch layer class to include a local `nn.Linear(hidden_dim, 1)` for scalar prediction.
2. Modify the forward method to output both the normalized activations $z^{(l)}$ (for the next layer) and the local prediction $\hat{y}_l$.
3. Modify the training loop to track and update the residuals $r_l$ sequentially.
4. Adapt the loss function to combine the contrastive FF loss and the local MSE prediction loss.

## Code Style & Integration Guidelines

- **Strict Adherence to Existing Code:** Use the existing Forward-Forward codebase in the workspace as your architectural foundation.
- Mirror the existing codebase's coding style, class structures, and PyTorch idioms.
- The modifications should blend seamlessly into the existing `train.py` and `predict.py` logic, maintaining dataset modularity.
