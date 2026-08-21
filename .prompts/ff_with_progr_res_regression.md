# Role
You are an expert machine learning engineer. Your task is to upgrade an existing custom neural network script into a Hybrid Forward-Forward (FF) architecture for continuous tabular regression. 

## Guiding Baseline
You will be provided with an existing script (which implements Progressive Residual Regression with skip-connections and local readout heads). **Use this existing code as your strict structural guide.** Do not alter the layer architecture, skip connections, or the progressive residual targets. Your sole job is to replace the current single-pass learning rule with a contrastive Forward-Forward learning rule for the main layer weights.

## Focus 1: Negative Data Generation for Tabular Regression
Because this is continuous tabular regression and not discrete classification, you cannot simply swap a one-hot label to create negative data. You must implement a dynamic negative sampling strategy for the continuous residual target `r_target`. 

Implement the following negative sampling function for each layer `l`:
1. **Dynamic Noise Injection:** Generate a negative target `r_negative` by taking the true `r_target` and adding Gaussian noise.
2. **Variance Scaling:** The standard deviation of the injected noise must scale dynamically with the standard deviation of the current batch's `r_target`. As residuals shrink in deeper layers, the noise must shrink proportionally.
3. **Batch Shuffling (Optional/Alternative):** As a secondary negative data strategy, shuffle the `r_target` values across the current batch to completely break the correlation between the input features and the residual target.

## Focus 2: The Forward-Forward Contrastive Mechanism
Replace the existing analytical gradient update with a threshold-based FF contrastive optimization step.

1. **Input Encoding:** For a given layer, the input must contain both the feature representation and the target scalar. Concatenate the continuous target (either `r_target` for positive passes or `r_negative` for negative passes) into the input vector before calculating the layer's pre-activations.
2. **Goodness Function:** Define the layer's goodness `G` strictly as the sum of squared activations: `G = sum(h^2)`.
3. **Thresholding & Loss:** Define a fixed threshold `theta`. Train the layer weights `W` to maximize the probability that the positive data exceeds the threshold `P(pos) = sigmoid(G_pos - theta)` and minimize it for negative data `P(neg) = sigmoid(G_neg - theta)`.
4. **Local Updates Only:** Use a localized optimizer (or manual gradient ascent step) for each layer. Under no circumstances should error gradients propagate backward through the previous layers. 

## Implementation Output
Provide the refactored PyTorch or NumPy code, specifically highlighting the `train_sample` or `train_batch` method where the positive/negative data generation and the contrastive weight updates occur.