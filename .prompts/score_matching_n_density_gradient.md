# TASK: Implement Score-Matching & Density Gradient Forward-Forward Regression

## Objective
Implement a score-matching Forward-Forward (FF) model where layer goodness $G(x, y)$ models an unnormalized continuous conditional log-density surface $\log p(y|x)$. Test-time prediction is performed by optimizing $y$ via gradient ascent directly on the learned goodness surface.

## Mathematical Formulation
1. **Target Noise Perturbation**:
   - **Positive Sample**: True pair $(x, y_{true})$.
   - **Negative Sample**: Local noisy pair $(x, y_{noisy})$, where $y_{noisy} = y_{true} + \epsilon$ with $\epsilon \sim \mathcal{N}(0, \sigma_{noise}^2)$.

2. **Goodness & Layer Objective**:
   For layer $l$ receiving input $z = [x, y]$ (or concatenated hidden states and $y$):
   - Compute goodness $G_l(x, y) = \frac{1}{d_l} \sum_{i=1}^{d_l} \text{ReLU}(h_{l, i})^2$.
   - Train each layer independently to maximize goodness for true pairs and minimize goodness for perturbed pairs using binary cross-entropy with logits or soft-margin loss:
     $$\mathcal{L}_l = -\log \sigma(G_l(x, y_{true}) - \theta) - \log(1 - \sigma(G_l(x, y_{true} + \epsilon) - \theta))$$

3. **Inference Procedure (Score-Based Gradient Ascent)**:
   To predict $y$ for a test sample $x_{test}$:
   - Initialize $y^{(0)}$ at the dataset target mean (or a random value in range).
   - Enable gradients with respect to $y$: `y.requires_grad = True`.
   - Run $T$ gradient ascent steps (Langevin-style ascent) on total model goodness $G_{total}(x_{test}, y) = \sum_{l=1}^L G_l(x_{test}, y)$:
     $$y^{(t+1)} = y^{(t)} + \eta \nabla_y \sum_{l=1}^L G_l(x_{test}, y^{(t)}) + \sqrt{2\eta} \cdot z_t$$
     where $z_t \sim \mathcal{N}(0, I)$ is optional Langevin noise and $\eta$ is the step size.

## Implementation Instructions
1. Modify the FF layer forward pass to accept continuous $(x, y)$ pairs and evaluate scalar goodness values $G_l(x, y)$.
2. Implement a local noise generator function to produce fine-grained continuous negative pairs $(x, y + \epsilon)$.
3. Implement the layer-wise local training loop using the score-matching margin loss.
4. Write an inference module that takes $x_{test}$ and runs an iterative PyTorch autograd loop to optimize $y_{pred}$ to maximize goodness.
5. Base your implementation on the provided reference code structure below.

## Existing code
Use the existing code as coding guideline to fulfill the task:
- Under the `regression_datasets` directory, there is already a basic implementation of the forward-forward algorithm for regression tasks in `forward_once_regression_multiple_optimized_LR.py` and `predict.py`.
- There should be two files created: One that trains and saves the model and another that loads the model and outputs the predictions of trained model like in `predict.py`
- For now, the only tested dataset should be the california housing dataset but implement it modularly so that the datasets are interchangably