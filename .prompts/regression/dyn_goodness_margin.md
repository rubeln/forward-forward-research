# TASK: Implement Forward-Forward Regression with Dynamic Goodness Margins

## Objective

Implement a "Dynamic Goodness Margins" ($\theta$ Annealing) mechanism for Forward-Forward (FF) regression. Instead of using a static threshold $\theta$ across all layers, deeper layers must enforce a progressively stricter margin between positive and negative goodness scores. This prevents "Lazy Depth," where deeper layers merely copy the activations of the first layer without refining the continuous feature separation.

## Mathematical Formulation

1. **Dynamic Threshold Setup:**
   Define a sequence of thresholds $\theta_l$ for each layer $l \in \{1, \dots, L\}$ such that the threshold strictly increases with depth (e.g., $\theta_1 = 2.0, \theta_2 = 4.0, \theta_3 = 8.0$).
2. **Layer Goodness:**
   $G_l(z) = \sum_i (h_l)_i^2$
3. **Layer-Specific Loss Function:**
   Apply the dynamic threshold $\theta_l$ to the logistic loss for layer $l$:
   $\mathcal{L}_l = \log(1 + e^{-\gamma (G_l(z_{pos}) - \theta_l)}) + \log(1 + e^{\gamma (G_l(z_{neg}) - \theta_l)})$
   - This forces the activations $h_l$ to generate much higher magnitudes for positive samples, and much lower magnitudes for negative samples, as depth increases.

## Implementation Instructions

1. Update the configuration/hyperparameter setup to accept a list of thresholds (e.g., `thetas = [2.0, 4.0, 8.0, 16.0]`) instead of a single float.
2. Modify the layer iteration inside the training loop so that when layer $l$ computes its local loss, it pulls $\theta_l$ from the list.
3. Keep the target representation (raw scalar $y$) and negative sampling strategy constant to isolate the effect of the dynamic margins.
4. Implement standard grid-search inference using the sum of goodnesses across all layers.

## Code Style & Integration Guidelines

- **Strict Adherence to Existing Code:** Rely heavily on the existing Forward-Forward workspace files. Use them as the strict guide for code style, structure, and variable naming conventions.
- Ensure the changes do not break the modularity of the datasets (e.g., California Housing).
- The training and prediction scripts should maintain the exact same input/output API as the reference codebase.
