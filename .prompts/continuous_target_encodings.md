# TASK: Implement Forward-Forward Regression using Random Fourier Target Encodings

## Objective
Refactor/extend the provided Forward-Forward (FF) regression codebase to map 1D continuous targets $y \in \mathbb{R}$ into a high-dimensional continuous embedding space $\phi(y) \in \mathbb{R}^{d_y}$ using Random Fourier Features (RFF). This transforms scalar target regression into a smooth feature-matching problem across FF layers.

## Mathematical Formulation
1. **Target Encoding**: Given a scalar target $y \in \mathbb{R}$, project it into $d_y$ dimensions via:
   $$\phi(y) = \sqrt{\frac{2}{d_y}} \left[ \cos(2\pi \mathbf{B} y + \mathbf{b}), \sin(2\pi \mathbf{B} y + \mathbf{b}) \right]$$
   where $\mathbf{B} \sim \mathcal{N}(0, \sigma_{fourier}^2)$ is a fixed (non-trainable) projection vector of shape $(d_y / 2, 1)$, and $\mathbf{b} \sim \text{Uniform}(0, 2\pi)$.

2. **Input Augmentation**: For layer 1, concatenate the input features $x \in \mathbb{R}^{d_x}$ with the encoded target $\phi(y) \in \mathbb{R}^{d_y}$ to form $z^{(0)} = [x, \phi(y)] \in \mathbb{R}^{d_x + d_y}$.

3. **Positive vs. Negative Samples**:
   - **Positive Pair**: $(x, \phi(y_{true}))$
   - **Negative Pair**: $(x, \phi(y_{neg}))$, where $y_{neg}$ is sampled either uniformly from $[\min(y), \max(y)]$ or as a perturbed target $y_{true} + \Delta y$.

4. **Layer Goodness & Loss**:
   For layer $l$ with activations $h_l = \text{ReLU}(W_l z^{(l-1)} + b_l)$, normalize activations prior to passing to the next layer ($z^{(l)} = \frac{h_l}{\|h_l\|_2 + \epsilon}$).
   - **Goodness**: $G_l(z) = \sum_i (h_l)_i^2$
   - **Loss**: Logistic loss over goodness values:
     $$\mathcal{L}_l = \log(1 + e^{-\gamma (G_l(z_{pos}) - \theta)}) + \log(1 + e^{\gamma (G_l(z_{neg}) - \theta)})$$
     where $\theta$ is the goodness threshold and $\gamma$ is a scale hyperparameter.

5. **Inference (Test Time)**:
   Given an input $x_{test}$, estimate $y_{pred}$ by running a 1D grid search over $K$ candidate target values $\{y_1, y_2, \dots, y_K\} \in [\min(y), \max(y)]$ and selecting the candidate that maximizes total goodness across all layers:
   $$\hat{y} = \arg\max_{y_k} \sum_{l=1}^L G_l(x_{test}, \phi(y_k))$$

## Implementation Instructions
1. Create a PyTorch `FourierTargetEncoder(nn.Module)` class with configurable embedding dimension `d_y` and scale factor `sigma_fourier`.
2. Update the FF Layer and Model classes to handle the concatenated input shapes.
3. Write a training loop that computes layer-wise local loss using positive and negative target encodings.
4. Write an inference function using grid evaluation (or fine-grained gradient search) to evaluate continuous test prediction MSE/MAE.
5. Base your implementation on the provided reference code structure below.

## Existing code
Use the existing code as coding guideline to fulfill the task:
- Under the `regression_datasets` directory, there is already a basic implementation of the forward-forward algorithm for regression tasks in `forward_once_regression_multiple_optimized_LR.py` and `predict.py`.
- There should be two files created: One that trains and saves the model and another that loads the model and outputs the predictions of trained model like in `predict.py`
- For now, the only tested dataset should be the california housing dataset but implement it modularly so that the datasets are interchangably