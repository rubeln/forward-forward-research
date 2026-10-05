# TASK: Implement a Forward-Forward Regression Network with Distance-Aware Negative Sampling

## Objective

Implement a continuous-variable adaptation of the Forward-Forward (FF) algorithm for regression. You will split the pipeline into two separate Python scripts: one for dataset generation (Positive/Negative splits using Distance-Aware Negative Sampling) and one for layer-wise FF model training.

You must use my existing `forward_once_regression_multiple.py` (or equivalent Forward-Once script in the workspace) as a strict reference guide for how to import datasets, scale features, and structure the data loading functions.

---

## Required Project Structure

You will create two new scripts and two new directories:

- `data/` (Directory to save generated datasets)
- `models/` (Directory to save trained model weights)
- `1_generate_ff_data.py` (Generates and saves the contrastive data)
- `2_train_ff_regression.py` (Trains the FF model and saves it)

---

## TASK 1: Data Generation (`1_generate_ff_data.py`)

Create a script that loads the datasets (using the exact same logic/imports as the existing Forward-Once workspace script) and generates static positive and negative datasets.

### Distance-Aware Negative Sampling Formulation

For classification, FF randomly swaps labels. For regression, this breaks the continuous topology. Instead, use a distance margin $\Delta$.
For each sample $(x_i, y_i)$ in the training set:

1.  **Positive Data:** The true sample $(x_i, y_i)$.
2.  **Negative Data:** Generate two negative samples for every positive sample by forcing a structurally large error:
    - $y_{neg1} = y_i + \Delta$
    - $y_{neg2} = y_i - \Delta$
    - _Implementation note:_ Define $\Delta$ dynamically per dataset as $\Delta = 1.0 \times \text{std}(y_{train})$.

### Script Requirements

1.  Load and standardize $X$ and $y$ (StandardScaler) as done in the Forward-Once script.
2.  Generate the positive array and the negative array.
3.  Save the preprocessed splits as `.npz` files in the `data/` folder (e.g., `data/california_housing_ff.npz`). The file must contain `X_train`, `y_train_pos`, `y_train_neg`, `X_test`, `y_test`.

---

## TASK 2: Model Training (`2_train_ff_regression.py`)

Create a pure NumPy implementation of a layer-wise Forward-Forward multi-layer perceptron.

### Network Architecture & FF Mechanics

Unlike standard backpropagation, labels must be embedded into the input, and layers are trained one by one using a Goodness function.

1.  **Label Embedding:**
    To pass data into Layer 1, concatenate the input features $x$ with the target variable $y$.
    - Positive input: $x_{pos} = \text{concatenate}([x, y_{pos}])$
    - Negative input: $x_{neg} = \text{concatenate}([x, y_{neg}])$
    - _Note:_ Ensure both are $L_2$ normalized after concatenation before passing to the weight matrix.

2.  **Layer-wise Goodness Training:**
    For each layer $l$, the activations are $h = \text{ReLU}(x \cdot W_l)$.
    The Goodness function is the sum of squared activations: $G = \sum h^2$.
    Use the logistic loss function to push Goodness above a threshold $\theta$ for positive data, and below $\theta$ for negative data:
    $$Loss = \log(1 + \exp(-(G_{pos} - \theta))) + \log(1 + \exp(G_{neg} - \theta))$$
    Calculate gradients manually via NumPy and update $W_l$ using Adam or standard SGD. Train Layer $l$ for $N$ epochs before freezing it and passing the _positive_ activations forward to train Layer $l+1$.

3.  **Inference via Linear Readout Head:**
    Since testing thousands of continuous $y$ values during inference to find the highest Goodness is computationally impossible, use the standard FF regression workaround:
    - After all FF layers are trained and frozen, pass the original $X\_train$ through the network _without_ concatenating any $y$ (pad the $y$ dimension with zeros).
    - Collect the final layer's representations.
    - Train a simple analytical Ridge Regression head ($W_{readout}$) to map these final representations to the true continuous $y_{train}$.

### Script Requirements

1.  Load the `.npz` data from the `data/` folder.
2.  Implement the layer-wise training loop.
3.  Evaluate on the test set (using the zero-padded forward pass and the linear readout head) and print the MSE and R^2 scores, matching the console output style of the Forward-Once script.
4.  **Save the Model:** Once training is complete, save the network's weights (the list of $W_l$ matrices) and the $W_{readout}$ weights to the `models/` directory using `np.savez` (e.g., `models/ff_model_california.npz`).

## Constraints

- Do not use PyTorch, TensorFlow, or JAX. Use pure NumPy.
- Stick strictly to the mathematical definition of Distance-Aware Negative Sampling provided above.
