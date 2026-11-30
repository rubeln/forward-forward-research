# Task: Generate three thesis figures from the actual implementation

Context: My thesis describes a Forward-Forward regression method ("Residual Goodness Landscapes"). Each layer l scores a grid of M candidate target values v_{l,m}. The goodness G_{l,m}(x) is the mean of squared ReLU activities of the layer for input x and candidate v_{l,m}. Softmax with sharpness chi turns the goodness values into p_l. The training target is a two-hot encoding varpi over the two grid points next to the target. Layers are trained greedily on residual targets. The loss is cross-entropy, with gradient dL/dG = chi * (p - varpi). Weights are selected on a validation set by the lowest validation MSE of the raw readout.

First locate the relevant code (layer forward pass, goodness, two-hot encoding, softmax and loss, training loop, validation checkpointing). Do NOT change the model or training logic. Add only plotting and logging code, in a separate script or module. If logging hooks are needed, make them optional and off by default.

## Global requirements
- Use Matplotlib. Output vector PDFs to `latex/tex/img/` with a fixed seed so runs are reproducible.
- Width 6.3 in, serif font that matches LaTeX (`text.usetex` if available, otherwise `font.family="serif"`), font size 9-10, colorblind-safe colors, light grid, no title (the LaTeX caption is used).
- Use one small, fast, representative dataset and configuration (state which one in your answer).
- Provide one script per figure plus a short README line on how to run them.
- Report the exact config used (dataset, M, chi, E, learning rate, layer index) so I can state it in the caption.

## Figure 1: Grid distribution vs. two-hot target
File: `fig_rgl_softmax_twohot.pdf`
- Take one trained layer and one validation sample (choose one where the target lies between two grid points).
- Panel (a) is a bar plot over the grid values v_{l,m}: the two-hot target varpi, with the true target marked by a vertical dashed line.
- Panel (b) shows p_l(x) over the same grid for the layer at three stages: after initialization (before training), after about 1 epoch, and after training ends. Use the same y-axis in all panels. Mark the mean sum_m p_m v_m (the readout) with a vertical line in each panel.
- Show the goodness values G_{l,m} in a thin secondary row or marker if easy, but it is optional.
- Needs saved layer weights or snapshots at those stages. Add optional snapshotting in the training loop if necessary.

## Figure 4: Local gradient signal in one layer (schematic made from real numbers)
File: `fig_rgl_gradient_signal.pdf`
- For one mini-batch sample, plot over the candidates m: p_{l,m}, varpi_{l,m}, and the resulting gradient dL/dG_{l,m} = chi (p - varpi), as three stacked panels sharing the x-axis. Verify numerically that the gradient sums to zero over m, and print the check.
- Also verify with autograd (or finite differences) that the closed-form gradient of the loss with respect to the weights matches the code's gradient. Print the max absolute difference. This confirms Eq. `rgl-grad-w` for the thesis.
- Additionally, verify that the gradient with respect to the earlier layers' parameters is exactly zero or not computed (the context u_l is detached), and print the result. Do not include this check in the figure.
- I will draw the block diagram of the layer in TikZ myself, so only produce the data-driven plot.

## Figure 6: Validation checkpointing curve
File: `fig_rgl_validation_checkpoint.pdf`
- Train layer 1 (and optionally layers 2-3 as separate lines or subplots) and log the validation error V_l (the MSE of the raw readout on the residual validation target) at every E_val epochs and after the last epoch. Log the training loss (cross-entropy) as well.
- Plot V_l over epochs (left axis) and the training cross-entropy (right axis, lighter color).
- Mark the epoch with the lowest V_l with a marker and a vertical dotted line, and annotate "retained". Mark the final epoch and show that its V_l is higher, if that is what happens in the run. If it does not happen in this config, find a config (for example a larger E, a larger learning rate or smaller weight decay) where overfitting is visible, and state which one you used.
- Use a logarithmic y-axis if the range is large.

Deliver: the scripts, the generated PDFs, the exact configs, and the printed verification results for figure 4.