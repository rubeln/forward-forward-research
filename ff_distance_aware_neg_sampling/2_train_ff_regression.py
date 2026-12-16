"""
2_train_ff_regression.py – Distance-Aware Negative Sampling: FF Model Training
=================================================================================
Companion script #2 (of 2), see ../.prompts/distance_aware_negative_sampling.md.
Loads the Positive/Negative .npz splits written by 1_generate_ff_data.py and trains
a pure-NumPy, layer-wise Forward-Forward regressor -- no PyTorch/backprop, and (per
task instructions).

Algorithm (see DistanceAwareFFRegressor below for the full derivation):
  1. Label embedding: layer 0's input is L2-normalized concat([x, y]), once for
     the true positive y and once per Distance-Aware negative y (y +/- Delta).
  2. Layer-wise Goodness training: each hidden layer l is trained for
     EPOCHS_PER_LAYER epochs of per-sample SGD on the logistic goodness loss
         L = softplus(-(G_pos - theta)) + sum_k softplus(G_neg_k - theta),   G = sum(h**2)
     then frozen; its (L2-normalized) raw positive/negative activations become the
     next layer's inputs (standard greedy FF layer-wise training, Hinton-style).
  3. Readout: after all layers are frozen, X is forwarded once more with the label
     slot zero-padded (no y leakage) to collect every layer's raw activations,
     which are concatenated into a single feature vector and fed to one closed-form
     Ridge Regression head.

Usage:
    python3 2_train_ff_regression.py
    python3 2_train_ff_regression.py --datasets California_Housing
    python3 2_train_ff_regression.py --epochs_per_layer 30 --lr 5e-4

Training curves: after every epoch (--monitor_every) a throw-away Ridge head is fitted
on the layers trained so far and its train/test MSE (standardized target) is written to
results_plots/<tag>_history.csv and plotted to results_plots/<tag>_mse.png (see
plot_training.py, which can also replot from the CSV without retraining). The monitor
is read-only: it does not touch the weights or the RNG.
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
OUT_DIR    = "results_plots"     # per-epoch train/test MSE curves (CSV + PNG)
MONITOR_EVERY = 1                # record MSE every N epochs per layer (0 = off)
PROJECT    = "ff_distance_aware_neg_sampling"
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
    embedding); every deeper layer l>0 simply takes the previous (frozen)
    layer's L2-normalized activation as its input -- classic Hinton-style
    greedy FF, with no skip connections back to the raw input.

    Each layer l computes h = ReLU(a @ W_l) and is pushed to satisfy
        G = sum(h**2) > theta   for positive (true-label) inputs
        G = sum(h**2) < theta   for negative (y +/- Delta) inputs
    via the logistic loss softplus(-(G_pos-theta)) + softplus(G_neg-theta) (see
    _train_layer / train()). Since h is already 0 wherever ReLU is inactive, no
    extra ReLU-derivative mask is needed in the gradient (dG/dh_j = 2*h_j is
    already 0 there).

    predict()/forward_layers_readout() never see y (the label slot is
    zero-padded): every hidden layer's raw activations are concatenated into a
    single feature vector and fed to one closed-form Ridge head (fit_readout()),
    keeping the "no backprop across layers" property.
    """

    def __init__(self, in_size: int, hidden=HIDDEN, theta: float = THETA, seed: int = SEED):
        self.in_size = in_size
        self.hidden  = list(hidden)
        self.theta   = theta
        rng = np.random.default_rng(seed)
        fan_in = [in_size + 1] + self.hidden[:-1]   # layer 0: x + y label slot; layer l>0: previous layer's width
        self.W = [rng.standard_normal((fi, fo)) * np.sqrt(2.0 / fi)
                  for fi, fo in zip(fan_in, self.hidden)]
        self.w_readout = None   # set by fit_readout()

    def _layer0_inputs(self, X: np.ndarray, y_col: np.ndarray) -> np.ndarray:
        return _l2_norm_rows(np.concatenate([X, y_col.reshape(-1, 1)], axis=1))

    def train(self, X_train: np.ndarray, y_train_pos: np.ndarray, y_train_neg: np.ndarray,
             lr: float = LR_FF, epochs_per_layer: int = EPOCHS_PER_LAYER,
             grad_clip: float = GRAD_CLIP, rng=None, monitor=None):
        """Greedy layer-wise training: train layer l, freeze it, forward both the
        positive and every negative representation to build layer l+1's inputs,
        repeat.

        monitor: optional read-only callback ``monitor(layer_idx, epoch, mean_loss)``
        called after every epoch (layer_idx is 0-based, epoch 1-based). It must not
        modify the model or consume ``rng``; off by default."""
        if rng is None:
            rng = np.random.default_rng(SEED + 1)

        A_pos = self._layer0_inputs(X_train, y_train_pos)
        A_neg_list = [self._layer0_inputs(X_train, y_train_neg[:, k])
                      for k in range(y_train_neg.shape[1])]

        for l, W in enumerate(self.W):
            print(f"\n  [Layer {l + 1}/{len(self.W)}]  fan_in={W.shape[0]}  fan_out={W.shape[1]}")
            on_epoch = None if monitor is None else (lambda ep, loss, l=l: monitor(l, ep, loss))
            _, final_loss = _train_layer(W, A_pos, A_neg_list, self.theta, lr,
                                        epochs_per_layer, grad_clip, rng,
                                        log_prefix=f"L{l + 1} ", on_epoch=on_epoch)
            print(f"  -> Layer {l + 1} frozen  (final mean_loss={final_loss:.4f})")

            if l < len(self.W) - 1:   # freeze & forward for the next layer
                A_pos = _l2_norm_rows(relu(A_pos @ W))
                A_neg_list = [_l2_norm_rows(relu(A_neg @ W)) for A_neg in A_neg_list]

    def forward_layers_readout(self, X: np.ndarray, n_layers: int = None) -> list:
        """Zero-padded (no label leakage) forward pass; returns every hidden
        layer's raw (un-normalized) activations for the concatenated Ridge
        readout head. n_layers limits the pass to the first n_layers layers
        (default: all)."""
        Ws = self.W if n_layers is None else self.W[:n_layers]
        y_zero = np.zeros(X.shape[0])
        A = self._layer0_inputs(X, y_zero)
        layer_acts = []
        for l, W in enumerate(Ws):
            H = relu(A @ W)
            layer_acts.append(H)
            if l < len(Ws) - 1:
                A = _l2_norm_rows(H)
        return layer_acts

    def readout_mse(self, X_train, y_train, X_test, y_test,
                    ridge_lambda: float = RIDGE_LAMBDA, n_layers: int = None) -> tuple:
        """(train_mse, test_mse) on the standardized target of a throw-away Ridge
        head fitted on the first n_layers layers. Read-only: self.w_readout and the
        weights are untouched. Used to monitor training progress."""
        R_tr = np.concatenate(self.forward_layers_readout(X_train, n_layers), axis=1)
        R_te = np.concatenate(self.forward_layers_readout(X_test, n_layers), axis=1)
        w = _ridge_fit(R_tr, y_train, ridge_lambda)
        return (float(np.mean((_ridge_predict(R_tr, w) - y_train) ** 2)),
                float(np.mean((_ridge_predict(R_te, w) - y_test) ** 2)))

    def fit_readout(self, X_train: np.ndarray, y_train_pos: np.ndarray, ridge_lambda: float = RIDGE_LAMBDA):
        """Fit a single closed-form Ridge head on the concatenation of every
        hidden layer's raw activations (standard Hinton-style FF readout)."""
        R = np.concatenate(self.forward_layers_readout(X_train), axis=1)
        self.w_readout = _ridge_fit(R, y_train_pos, ridge_lambda)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_readout is None:
            raise RuntimeError("fit_readout() must be called before predict()")
        R = np.concatenate(self.forward_layers_readout(X), axis=1)
        return _ridge_predict(R, self.w_readout)


def _train_layer(W: np.ndarray, A_pos: np.ndarray, A_neg_list: list,
                 theta: float, lr: float, epochs: int, grad_clip: float,
                 rng: np.random.Generator, log_prefix: str = "", on_epoch=None) -> tuple:
    """Per-sample SGD training of a single FF layer's weight matrix (in place).

    A_pos: (n, fan_in) L2-normalized positive inputs to this layer.
    A_neg_list: list of (n, fan_in) arrays, one per negative variant.
    on_epoch: optional read-only callback ``on_epoch(epoch, mean_loss)`` after each epoch.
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
        if on_epoch is not None:
            on_epoch(ep, mean_loss)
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
    payload["w_readout"] = model.w_readout
    payload["hidden"] = np.array(model.hidden)
    payload["theta"] = np.array(model.theta)
    payload["in_size"] = np.array(model.in_size)
    np.savez(path, **payload)


def save_history(path: str, history: dict):
    """Write the per-epoch training curves (see train_and_evaluate) as CSV."""
    cols = list(history)
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for row in zip(*(history[c] for c in cols)):
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + "\n")


# ─── Training & evaluation per dataset ──────────────────────────────────────

def train_and_evaluate(data, hidden=HIDDEN, theta=THETA, lr=LR_FF,
                       epochs_per_layer=EPOCHS_PER_LAYER, grad_clip=GRAD_CLIP,
                       ridge_lambda=RIDGE_LAMBDA, seed=SEED, tag="dataset_target",
                       monitor_every=0, history=None):
    """monitor_every > 0 records train/test MSE every that many epochs into `history`
    (a dict, filled in place): after each monitored epoch of layer l, a throw-away
    Ridge head is fitted on layers 1..l (earlier ones frozen, layer l as it currently
    is) and evaluated on the standardized target. Read-only: no effect on training."""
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

    monitor = None
    if monitor_every > 0 and history is not None:
        history.update(step=[], layer=[], epoch=[], loss=[], train_mse=[], test_mse=[])

        def monitor(l, ep, loss):
            if ep % monitor_every and ep != epochs_per_layer:
                return
            tr, te = model.readout_mse(X_train, y_train_pos, X_test, y_test, ridge_lambda, n_layers=l + 1)
            for key, val in zip(history, (l * epochs_per_layer + ep, l + 1, ep, float(loss), tr, te)):
                history[key].append(val)

    model.train(X_train, y_train_pos, y_train_neg, lr=lr, epochs_per_layer=epochs_per_layer,
               grad_clip=grad_clip, rng=rng, monitor=monitor)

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

    print("=" * 62)
    print("  Forward-Forward Regression -- Distance-Aware Negative Sampling")
    print(f"  Architecture: input(+y) -> {' -> '.join(str(h) for h in hidden)}")
    print(f"  theta={args.theta}  lr={args.lr}  epochs_per_layer={args.epochs_per_layer}  "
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
            history = {}
            model, (mae, mse, r2) = train_and_evaluate(
                data, hidden=hidden, theta=args.theta, lr=args.lr,
                epochs_per_layer=args.epochs_per_layer, grad_clip=args.grad_clip,
                ridge_lambda=args.ridge_lambda, tag=tag, seed=seed,
                monitor_every=args.monitor_every, history=history)

            print(f"\n  -> Test (original scale)  MAE={mae:.4f}  MSE={mse:.4f}  R^2={r2:.4f}")

            model_path = os.path.join(MODELS_DIR, f"{tag}_ff_distance_aware{seed_suffix(seed)}.npz")
            save_model(model_path, model)
            print(f"  -> Model saved: {model_path}")

            if history:
                os.makedirs(OUT_DIR, exist_ok=True)
                hist_path = os.path.join(OUT_DIR, f"{tag}_history{seed_suffix(seed)}.csv")
                save_history(hist_path, history)
                print(f"  -> Training curves saved: {hist_path}")
                if not args.no_plot and seed == SEED:
                    from plot_training import plot_history
                    print(f"  -> Plot saved: {plot_history(hist_path)}")

            summary.append((f"{tag}{seed_suffix(seed)}", mae, mse, r2))

    print(f"\n{'='*62}")
    print("  Summary")
    print("=" * 62)
    for tag, mae, mse, r2 in summary:
        print(f"  {tag:<40s}  MAE={mae:.4f}  MSE={mse:.4f}  R^2={r2:.4f}")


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
    ap.add_argument("--theta", type=float, default=THETA,
                    help=f"goodness threshold theta (default: {THETA})")
    ap.add_argument("--lr", type=float, default=LR_FF,
                    help=f"per-layer SGD learning rate (default: {LR_FF})")
    ap.add_argument("--epochs_per_layer", type=int, default=EPOCHS_PER_LAYER,
                    help=f"training epochs per layer before freezing (default: {EPOCHS_PER_LAYER})")
    ap.add_argument("--grad_clip", type=float, default=GRAD_CLIP,
                    help=f"per-sample gradient-norm clip (default: {GRAD_CLIP})")
    ap.add_argument("--ridge_lambda", type=float, default=RIDGE_LAMBDA,
                    help=f"L2 regularization for the Ridge readout head (default: {RIDGE_LAMBDA})")
    ap.add_argument("--monitor_every", type=int, default=MONITOR_EVERY,
                    help=f"record train/test MSE every N epochs of each layer for {OUT_DIR}/ "
                         f"(0 = off; default: {MONITOR_EVERY})")
    ap.add_argument("--no_plot", action="store_true",
                    help="only write the history CSV; plot later with plot_training.py")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
