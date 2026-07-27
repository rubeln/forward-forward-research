# TASK: Implement Single-Pass Non-Contrastive FF Regression using HSIC Goodness

## Objective
Implement a single-pass Forward-Forward regression model that completely eliminates negative target samples. Instead of contrastive real/fake classification, each layer's local goodness objective is set to maximize the Hilbert-Schmidt Independence Criterion (HSIC) between hidden layer activations $H_l \in \mathbb{R}^{B \times d_h}$ and continuous target batch $Y \in \mathbb{R}^{B \times 1}$.

## Mathematical Formulation
1. **Kernel Calculations**:
   For a mini-batch of size $B$:
   - Compute Gaussian RBF kernel matrix for hidden representations $H \in \mathbb{R}^{B \times d_h}$:
     $$K_{ij} = \exp\left(-\frac{\|h_i - h_j\|_2^2}{2\sigma_H^2}\right)$$
   - Compute Gaussian RBF kernel matrix for continuous targets $Y \in \mathbb{R}^{B \times 1}$:
     $$L_{ij} = \exp\left(-\frac{\|y_i - y_j\|_2^2}{2\sigma_Y^2}\right)$$

2. **Centered HSIC Loss**:
   Define the centering matrix $H_c = \mathbf{I}_B - \frac{1}{B}\mathbf{1}\mathbf{1}^T$.
   The empirical HSIC value between activations and targets is:
   $$\text{HSIC}(H, Y) = \frac{1}{(B - 1)^2} \text{Tr}(K H_c L H_c)$$
   To prevent activation collapse and retain input information, compute input-activation HSIC $\text{HSIC}(H, X)$ using input kernel $M_{ij} = \exp\left(-\frac{\|x_i - x_j\|_2^2}{2\sigma_X^2}\right)$.

3. **Layer Loss Objective**:
   Minimize the negative HSIC objective independently per layer (single forward pass, positive target pairs only):
   $$\mathcal{L}_l = -\text{HSIC}(H_l, Y) + \lambda \text{HSIC}(H_l, X)$$
   (where $\lambda \ge 0$ is a regularizer controlling information retention).

4. **Inference Readout**:
   Because layers are trained to maximize dependence with $Y$ without explicit $y$-input concatenation during forward evaluation:
   - Train a fast linear readout head $W_{out}$ (Ridge Regression or single linear layer) on top of frozen hidden activations $H_L$ to output continuous scalar predictions $\hat{y} = W_{out} h_L$.

## Implementation Instructions
1. Implement a standalone differentiable PyTorch function `compute_hsic(A, B, sigma_A, sigma_B)` using vectorization (`torch.cdist` and matrix traces).
2. Refactor the layer-wise training loop to use a **single forward pass** per mini-batch (no negative samples or target masking).
3. Implement the local HSIC loss optimization step per layer using Adam/SGD.
4. Attach and train a simple linear readout head on top of the final layer activations to output continuous regression values during evaluation.
5. Base your implementation on the provided reference code structure below.

## Existing code
Use the existing code as coding guideline to fulfill the task:
- Under the `regression_datasets` directory, there is already a basic implementation of the forward-forward algorithm for regression tasks in `forward_once_regression_multiple_optimized_LR.py` and `predict.py`.
- There should be two files created: One that trains and saves the model and another that loads the model and outputs the predictions of trained model like in `predict.py`
- For now, the only tested dataset should be the california housing dataset but implement it modularly so that the datasets are interchangably