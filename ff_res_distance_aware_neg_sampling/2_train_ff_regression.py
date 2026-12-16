"""
2_train_ff_regression.py – Distance-Aware Negative Sampling: FF Model Training
=================================================================================
Companion script #2 (of 2), see ../.prompts/distance_aware_negative_sampling.md.
Loads the Positive/Negative .npz splits written by 1_generate_ff_data.py and trains
a pure-NumPy, layer-wise Forward-Forward regressor -- no PyTorch/backprop, and (per
task instructions).

Algorithm (see DistanceAwareFFRegressor below for the full derivation):
  1. Label embedding + Input Skip Connections: layer 0's input is L2-normalized
     concat([x, y]), once for the true positive y and once per Distance-Aware
     negative y (y +/- Delta). Every deeper layer l>0 additionally re-injects the
     raw input x alongside the previous (frozen) layer's activation so depth doesn't 
     erase access to the raw features.
  2. Layer-wise Goodness training: each hidden layer l is trained for
     EPOCHS_PER_LAYER epochs of per-sample SGD on the logistic goodness loss
         L = softplus(-(G_pos - theta)) + sum_k softplus(G_neg_k - theta),   G = sum(h**2)
     then frozen; its raw positive/negative activations (concatenated with x) become
     the next layer's inputs (standard greedy FF layer-wise training).
  3. Progressive Residual Readout: after all layers are frozen, X is forwarded once
     more with the label slot zero-padded (no y leakage) to collect every layer's raw
     activations, and each layer gets its own closed-form Ridge Regression head fit
     on the residual left over from the shallower layers' predictions -- the final
     prediction is the sum of every layer's local prediction.

Usage:
    python3 2_train_ff_regression.py
    python3 2_train_ff_regression.py --datasets California_Housing
    python3 2_train_ff_regression.py --epochs_per_layer 30 --lr 5e-4
"""

import argparse
import contextlib
import glob
import io
import os

import numpy as np

from perf_tracker import PerfRun, count_flops, peak_bytes, peak_bytes_scaled, split_tag

# ─── Seed & Hyperparameters ─────────────────────────────────────────────────

SEED = 42
np.random.seed(SEED)


def seed_list(n: int) -> list:
    """Seeds of a multi-seed run: SEED, SEED+1, ... (SEED itself is the legacy single run)."""
    return [SEED + i for i in range(max(1, int(n)))]


def seed_suffix(seed: int) -> str:
    """File-name suffix of a seed: empty for the base seed so legacy names stay valid."""
    return "" if seed == SEED else f"_s{seed}"

HIDDEN           = [64, 32, 16]   # Goodness layers (input(+y) -> 64 -> 32 -> 16)
THETA            = 2.0            # Goodness threshold theta (shared across all layers)
LR_FF            = 0.8e-3
EPOCHS_PER_LAYER = 66
GRAD_CLIP        = 1.0
RIDGE_LAMBDA     = 1.0            # L2 regularization of the analytic readout head

DATA_DIR   = "data"
MODELS_DIR = "models"
PROJECT    = "ff_res_distance_aware_neg_sampling"
MODE       = "forward_forward"   # same suffix as 3_predict.py


# ─── Numerically stable helper functions ────────────────────────────────────

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))

def _softplus(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))

def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-8)

def _l2_norm_rows(m: np.ndarray) -> np.ndarray:
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)


# ─── Distance-Aware Forward-Forward Regressor ───────────────────────────────

class DistanceAwareFFRegressor:
    """
    Layer-wise Forward-Forward regressor trained with Distance-Aware Negative
    Sampling. Layer 0 embeds the target directly into its input (label
    embedding). Every deeper layer l>0 re-injects the raw input x alongside the
    previous (frozen) layer's activation -- an Input Skip Connection so depth never 
    loses direct access to the raw features (unlike classic Hinton-style greedy FF).

    Each layer l computes h = ReLU(a @ W_l) and is pushed to satisfy
        G = sum(h**2) > theta   for positive (true-label) inputs
        G = sum(h**2) < theta   for negative (y +/- Delta) inputs
    via the logistic loss softplus(-(G_pos-theta)) + softplus(G_neg-theta) (see
    _train_layer / train()). Since h is already 0 wherever ReLU is inactive, no
    extra ReLU-derivative mask is needed in the gradient (dG/dh_j = 2*h_j is
    already 0 there).

    predict()/forward_layers_readout() never see y (the label slot is
    zero-padded): Instead of a single Ridge head on the final layer,
    every layer gets its own closed-form Ridge head (fit_readout()), fit
    sequentially on whatever residual the shallower layers' heads left
    unexplained -- the final prediction is the sum of every layer's local
    prediction. Keeping the same "no backprop across
    layers" property.
    """

    def __init__(self, in_size: int, hidden=HIDDEN, theta: float = THETA, seed: int = SEED):
        self.in_size = in_size
        self.hidden  = list(hidden)
        self.theta   = theta
        rng = np.random.default_rng(seed)
        # layer 0: x + y label slot; layer l>0: previous layer's width + raw x (skip connection)
        fan_in = [in_size + 1] + [h + in_size for h in self.hidden[:-1]]
        self.W = [rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi)
                  for fi, fo in zip(fan_in, self.hidden)]
        self.w_readout_list = [None] * len(self.hidden)   # set by fit_readout(), one per layer

    def _layer0_inputs(self, X: np.ndarray, y_col: np.ndarray) -> np.ndarray:
        return _l2_norm_rows(np.concatenate([X, y_col.reshape(-1, 1)], axis=1))

    def _skip_inputs(self, prev_act: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Layer l>0's input: previous (frozen) layer's raw activation, skip-
        connected with the raw input x, L2-normalized together."""
        return _l2_norm_rows(np.concatenate([prev_act, X], axis=1))

    def train(self, X_train: np.ndarray, y_train_pos: np.ndarray, y_train_neg: np.ndarray,
             lr: float = LR_FF, epochs_per_layer: int = EPOCHS_PER_LAYER,
             grad_clip: float = GRAD_CLIP, rng=None):
        """Greedy layer-wise training: train layer l, freeze it, forward both the
        positive and every negative representation (re-injecting the raw input x
        via the skip connection for l>0) to build layer l+1's inputs, repeat."""
        if rng is None:
            rng = np.random.default_rng(SEED + 1)

        A_pos = self._layer0_inputs(X_train, y_train_pos)
        A_neg_list = [self._layer0_inputs(X_train, y_train_neg[:, k])
                      for k in range(y_train_neg.shape[1])]

        for l, W in enumerate(self.W):
            print(f"\n  [Layer {l + 1}/{len(self.W)}]  fan_in={W.shape[0]}  fan_out={W.shape[1]}")
            _, final_loss = _train_layer(W, A_pos, A_neg_list, self.theta, lr,
                                        epochs_per_layer, grad_clip, rng,
                                        log_prefix=f"L{l + 1} ")
            print(f"  -> Layer {l + 1} frozen  (final mean_loss={final_loss:.4f})")

            if l < len(self.W) - 1:   # freeze & forward (with skip connection) for the next layer
                H_pos = relu(A_pos @ W)
                H_neg_list = [relu(A_neg @ W) for A_neg in A_neg_list]
                A_pos = self._skip_inputs(H_pos, X_train)
                A_neg_list = [self._skip_inputs(H_neg, X_train) for H_neg in H_neg_list]

    def forward_layers_readout(self, X: np.ndarray) -> list:
        """Zero-padded (no label leakage) forward pass; returns every hidden
        layer's raw (un-normalized) activations for the progressive residual
        Ridge readout heads."""
        y_zero = np.zeros(X.shape[0])
        A = self._layer0_inputs(X, y_zero)
        layer_acts = []
        for l, W in enumerate(self.W):
            H = relu(A @ W)
            layer_acts.append(H)
            if l < len(self.W) - 1:
                A = self._skip_inputs(H, X)
        return layer_acts

    def fit_readout(self, X_train: np.ndarray, y_train_pos: np.ndarray, ridge_lambda: float = RIDGE_LAMBDA):
        """Progressive Residual Regression: fit each layer's Ridge head on the
        residual left over by the shallower layers, in order."""
        residual = y_train_pos.copy()
        self.w_readout_list = []
        for R in self.forward_layers_readout(X_train):
            w = _ridge_fit(R, residual, ridge_lambda)
            residual = residual - _ridge_predict(R, w)
            self.w_readout_list.append(w)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.w_readout_list or any(w is None for w in self.w_readout_list):
            raise RuntimeError("fit_readout() must be called before predict()")
        y_pred = np.zeros(X.shape[0])
        for R, w in zip(self.forward_layers_readout(X), self.w_readout_list):
            y_pred += _ridge_predict(R, w)
        return y_pred


def _train_layer(W: np.ndarray, A_pos: np.ndarray, A_neg_list: list,
                 theta: float, lr: float, epochs: int, grad_clip: float,
                 rng: np.random.Generator, log_prefix: str = "") -> tuple:
    """Per-sample SGD training of a single FF layer's weight matrix (in place).

    A_pos: (n, fan_in) L2-normalized positive inputs to this layer.
    A_neg_list: list of (n, fan_in) arrays, one per negative variant.
    Returns (W, mean_loss_of_last_epoch).
    """
    n = A_pos.shape[0]
    mean_loss = float("nan")
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        total_loss = 0.0
        for i in perm:
            a_pos = A_pos[i]
            h_pos = relu(a_pos @ W)
            g_pos = float(np.sum(h_pos ** 2))
            s_pos = _sigmoid(theta - g_pos)          # d/dG softplus(-(G-theta)) = -sigmoid(theta-G)
            grad_W = np.outer(a_pos, -s_pos * 2.0 * h_pos)
            loss = float(_softplus(-(g_pos - theta)))

            for A_neg in A_neg_list:
                a_neg = A_neg[i]
                h_neg = relu(a_neg @ W)
                g_neg = float(np.sum(h_neg ** 2))
                s_neg = _sigmoid(g_neg - theta)      # d/dG softplus(G-theta) = sigmoid(G-theta)
                grad_W += np.outer(a_neg, s_neg * 2.0 * h_neg)
                loss += float(_softplus(g_neg - theta))

            gn = np.linalg.norm(grad_W)
            if gn > grad_clip:
                grad_W *= grad_clip / gn
            W -= lr * grad_W
            total_loss += loss

        mean_loss = total_loss / n
        if ep == 1 or ep % max(1, epochs // 4) == 0 or ep == epochs:
            print(f"    {log_prefix}epoch {ep:>3d}/{epochs}  mean_loss={mean_loss:.4f}")
    return W, mean_loss


# ─── Analytic Ridge regression readout ──────────────────────────────────────

def _ridge_fit(R: np.ndarray, y: np.ndarray, ridge_lambda: float) -> np.ndarray:
    """Closed-form Ridge Regression: w = (R_b^T R_b + lambda*I)^-1 R_b^T y,
    R_b = [R | 1] (bias column appended)."""
    n, d = R.shape
    R_b = np.concatenate([R, np.ones((n, 1))], axis=1)
    A = R_b.T @ R_b + ridge_lambda * np.eye(d + 1)
    b = R_b.T @ y
    return np.linalg.solve(A, b)

def _ridge_predict(R: np.ndarray, w: np.ndarray) -> np.ndarray:
    R_b = np.concatenate([R, np.ones((R.shape[0], 1))], axis=1)
    return R_b @ w


# ─── Metrics ─────────────────────────────────────────────────────────────────

def _metrics(pred: np.ndarray, true: np.ndarray) -> tuple:
    err = pred - true
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return mae, mse, r2


# ─── Saving the model ────────────────────────────────────────────────────────

def save_model(path: str, model: DistanceAwareFFRegressor):
    payload = {f"W_{l}": W for l, W in enumerate(model.W)}
    payload.update({f"w_readout_{l}": w for l, w in enumerate(model.w_readout_list)})
    payload["hidden"] = np.array(model.hidden)
    payload["theta"] = np.array(model.theta)
    payload["in_size"] = np.array(model.in_size)
    np.savez(path, **payload)


# ─── Training & evaluation per dataset ──────────────────────────────────────

def train_and_evaluate(data, hidden=HIDDEN, theta=THETA, lr=LR_FF,
                       epochs_per_layer=EPOCHS_PER_LAYER, grad_clip=GRAD_CLIP,
                       ridge_lambda=RIDGE_LAMBDA, seed=SEED, tag="dataset_target"):
    X_train, y_train_pos, y_train_neg = data["X_train"], data["y_train_pos"], data["y_train_neg"]
    X_test, y_test = data["X_test"], data["y_test"]
    ym, ys = float(data["y_mean"]), float(data["y_std"])

    model = DistanceAwareFFRegressor(X_train.shape[1], hidden=hidden, theta=theta, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # FLOPs/memory: training is a Python loop over samples -> measure on a few rows
    # (1 vs. 2 epochs separates per-epoch cost from one-off cost) and extrapolate.
    dname, oname = split_tag(tag)
    arch = f"{X_train.shape[1]}(+y)->" + "->".join(str(h) for h in hidden)
    perf = PerfRun(PROJECT, dname, oname, MODE, arch,
                   data=(X_train, y_train_pos, y_train_neg, X_test, y_test))
    n, k = len(X_train), min(32, len(X_train))

    def train_probe(mdl, X, y_pos, y_neg, epochs):
        with contextlib.redirect_stdout(io.StringIO()):
            mdl.train(X, y_pos, y_neg, lr=lr, epochs_per_layer=epochs, grad_clip=grad_clip,
                      rng=np.random.default_rng(0))

    def rows(r, epochs):
        return model, X_train[:r], y_train_pos[:r], y_train_neg[:r], epochs

    one = count_flops(train_probe, *rows(k, 1))
    epoch = count_flops(train_probe, *rows(k, 2)) - one
    perf.add("train", epoch / k, n * epochs_per_layer)     # SGD steps of all layers
    perf.add("forward", (one - epoch) / k, n)              # inputs/activations between layers
    peak = {"train": peak_bytes_scaled(train_probe, lambda r: rows(r, 1), n)}

    model.train(X_train, y_train_pos, y_train_neg, lr=lr, epochs_per_layer=epochs_per_layer,
               grad_clip=grad_clip, rng=rng)

    fit = lambda mdl, X, y: mdl.fit_readout(X, y, ridge_lambda=ridge_lambda)  # noqa: E731
    perf.add("readout_fit", count_flops(fit, model, X_train, y_train_pos))
    peak["readout_fit"] = peak_bytes(fit, model, X_train, y_train_pos)
    model.fit_readout(X_train, y_train_pos, ridge_lambda=ridge_lambda)

    predict = lambda mdl, X: mdl.predict(X)                                  # noqa: E731
    infer = count_flops(predict, model, X_test[:1])
    peak["inference"] = peak_bytes(predict, model, X_test[:1])
    perf.add("eval", count_flops(predict, model, X_test))
    if seed == SEED:  # FLOPs / memory are seed-independent: record them once (base seed)
        perf.finish(model, inference=infer, peak=peak,
                    extra={"epochs_per_layer": epochs_per_layer, "theta": theta,
                           "n_updates": n * epochs_per_layer * len(model.W), "batch_size": 1})

    pred_test_s = model.predict(X_test)
    pred_test = pred_test_s * ys + ym
    true_test = y_test * ys + ym
    mae, mse, r2 = _metrics(pred_test, true_test)

    return model, (mae, mse, r2)


# ─── Main program ────────────────────────────────────────────────────────────

def main(args):
    os.makedirs(MODELS_DIR, exist_ok=True)

    npz_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*_ff.npz")))
    if not npz_paths:
        raise FileNotFoundError(
            f"No *_ff.npz files found in {DATA_DIR}/ -- run 1_generate_ff_data.py first")

    dataset_filter = {n.strip() for n in args.datasets.split(",")} if args.datasets else None
    hidden = [int(h) for h in args.hidden.split(",")]

    theta_desc = (f"{args.theta} (fixed for all datasets)" if args.theta is not None
                  else "per-dataset (calibrated by 1_generate_ff_data.py)")
    print("=" * 62)
    print("  Forward-Forward Regression -- Distance-Aware Negative Sampling")
    print(f"  Architecture: input(+y) -> {' -> '.join(str(h) for h in hidden)}")
    print(f"  theta={theta_desc}  lr={args.lr}  epochs_per_layer={args.epochs_per_layer}  "
          f"ridge_lambda={args.ridge_lambda}")
    print(f"  Input       : {DATA_DIR}/   |   Output: {MODELS_DIR}/")
    print("=" * 62)

    summary = []
    for npz_path in npz_paths:
        tag = os.path.basename(npz_path)[: -len("_ff.npz")]
        if dataset_filter and not any(tag.startswith(d) for d in dataset_filter):
            continue

        print(f"\n{'='*62}\n  Dataset: {tag}\n{'='*62}")
        for seed in seed_list(args.seeds):
            seed_path = npz_path[: -len(".npz")] + seed_suffix(seed) + ".npz"
            if not os.path.exists(seed_path):
                print(f"  [WARNING] {seed_path} missing - run 1_generate_ff_data.py --seeds {args.seeds}")
                continue
            print(f"\n  --- seed {seed} ({args.seeds} seed(s) in total) ---")
            data = np.load(seed_path)
            theta = args.theta if args.theta is not None else (
                float(data["theta"]) if "theta" in data.files else THETA)
            model, (mae, mse, r2) = train_and_evaluate(
                data, hidden=hidden, theta=theta, lr=args.lr,
                epochs_per_layer=args.epochs_per_layer, grad_clip=args.grad_clip,
                ridge_lambda=args.ridge_lambda, tag=tag, seed=seed)

            print(f"\n  -> Test (original scale)  MAE={mae:.4f}  MSE={mse:.4f}  R^2={r2:.4f}  (theta={theta:.4f})")

            model_path = os.path.join(MODELS_DIR, f"{tag}_ff_distance_aware{seed_suffix(seed)}.npz")
            save_model(model_path, model)
            print(f"  -> Model saved: {model_path}")

            summary.append((f"{tag}{seed_suffix(seed)}", mae, mse, r2, theta))

    print(f"\n{'='*62}")
    print("  Summary")
    print("=" * 62)
    for tag, mae, mse, r2, theta in summary:
        print(f"  {tag:<40s}  MAE={mae:.4f}  MSE={mse:.4f}  R^2={r2:.4f}  theta={theta:.4f}")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="2_train_ff_regression",
        description="Train the Distance-Aware Negative Sampling Forward-Forward regressor "
                    "on the .npz splits written by 1_generate_ff_data.py.")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of seeds (SEED, SEED+1, ...), each retrained from scratch on "
                         "its own split; needs 1_generate_ff_data.py --seeds N (default: 1)")
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated subset of dataset/output tags to train (default: all)")
    ap.add_argument("--hidden", type=str, default=",".join(str(h) for h in HIDDEN),
                    help=f"comma-separated hidden layer widths (default: {HIDDEN})")
    ap.add_argument("--theta", type=float, default=None,
                    help="goodness threshold theta, fixed for all datasets; if omitted, each "
                         "dataset/output uses its own value calibrated by 1_generate_ff_data.py "
                         f"(falls back to {THETA} for .npz files written before that calibration existed)")
    ap.add_argument("--lr", type=float, default=LR_FF,
                    help=f"per-layer SGD learning rate (default: {LR_FF})")
    ap.add_argument("--epochs_per_layer", type=int, default=EPOCHS_PER_LAYER,
                    help=f"training epochs per layer before freezing (default: {EPOCHS_PER_LAYER})")
    ap.add_argument("--grad_clip", type=float, default=GRAD_CLIP,
                    help=f"per-sample gradient-norm clip (default: {GRAD_CLIP})")
    ap.add_argument("--ridge_lambda", type=float, default=RIDGE_LAMBDA,
                    help=f"L2 regularization for the Ridge readout head (default: {RIDGE_LAMBDA})")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
