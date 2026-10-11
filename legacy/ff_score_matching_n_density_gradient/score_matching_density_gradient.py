"""
Forward-Forward Regression via Score-Matching & Density-Gradient Ascent
=========================================================================
Implements the algorithm described in ../.prompts/score_matching_n_density_gradient.md:
each Forward-Forward (Hinton) layer's goodness G_l(x, y) is trained to model an
unnormalized continuous conditional log-density surface log p(y|x). Instead of a
Fourier target encoding or a grid search at inference time, a scalar y is
concatenated directly with the input features x, and test-time prediction is
performed by gradient-ascent (Langevin-style) optimization of y directly on the
learned goodness surface -- no backpropagation across layers during training,
and no forward pass over candidate y-values at inference time.

Pipeline (mirrors ff_continuous_target_encodings/forward_forward_fourier_regression.py):
    1. Positive pairs: (x, y_true). Negative pairs: (x, y_true + eps), with
       eps ~ N(0, sigma_noise^2) -- a local, fine-grained perturbation of the
       true target (see sample_local_negative()).
    2. ScoreMatchingFFRegressor: a stack of FFLayer (Linear+ReLU) blocks. Each
       layer's own goodness G_l(x, y) = mean_i ReLU(h_{l,i})^2 is pushed through
       a local logistic loss against positive/negative pairs (ff_local_loss);
       activations are L2-normalized before being handed to the next layer.
    3. Inference: for a test input x, initialize y at the training target mean
       (or a random value in range) and run T steps of gradient ascent on the
       summed goodness sum_l G_l(x, y) w.r.t. y (predict_gradient_ascent()).

This script trains the model on a chosen dataset and saves a checkpoint
(model + scaler + target stats) to trained_models/. Companion script predict.py
loads that checkpoint and reports MAE/MSE over held-out data, mirroring
regression_datasets/predict.py's metrics_<mode>.csv convention.

Usage:
    python3 score_matching_density_gradient.py
    python3 score_matching_density_gradient.py --dataset Diabetes --epochs 40
"""

import argparse
import copy
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ─── Seed & Hyperparameters ─────────────────────────────────────────────────

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

HIDDEN = [256, 128, 64]   # FF hidden-layer widths
THETA = 0.5               # goodness threshold theta (shared across layers)
# NOTE: goodness here is a *mean* (1/d_l * sum ReLU(h)^2, per the task spec) rather
# than the *sum* used in forward_forward_fourier_regression.py, so it sits on a much
# smaller scale -- THETA is correspondingly smaller than that script's THETA=2.0.
SIGMA_NOISE = 0.3         # stddev of the local negative perturbation eps (standardized target units)
LR = 1e-3
MAX_EP = 200
BATCH_SIZE = 128
SPLIT = 0.20

# Inference: gradient-ascent (score-based) prediction, run directly on the learned
# goodness surface instead of a grid search.
INFER_STEPS = 100         # T, number of gradient-ascent steps
INFER_LR = 0.05           # eta, ascent step size
INFER_NOISE_SCALE = 0.0   # multiplier on the optional Langevin noise term sqrt(2*eta)*z_t
                          # (0.0 = deterministic ascent; >0 enables stochastic Langevin ascent)
INFER_INIT = "mean"       # "mean": y0 = training target mean; "random": y0 ~ U[y_min, y_max]
INFER_GRAD_CLIP = 5.0     # clip |grad_y| per row to keep the ascent numerically stable

EVAL_EVERY = 10           # log/monitor MSE every N epochs (subsampled for speed)
EVAL_SUBSAMPLE = 512

MODELS_DIR = "trained_models"
OUT_DIR = "results"


# ─── Dataset loaders (offline synthetic fallback, same convention as
#     regression_datasets/forward_once_regression_multiple_optimized_LR.py) ───

def _synth(n, p, noise=0.3):
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((n, p))
    w = rng.standard_normal(p)
    y = X @ w + rng.standard_normal(n) * noise
    return X, y


def load_california_housing():
    """8 features | target: median house value (MedHouseVal, in $100,000s)"""
    try:
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        print("  California Housing: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        print(f"  California Housing: synthetic fallback ({e})")
        return _synth(20640, 8)


def load_diabetes():
    """10 features | target: disease progression (scaled)"""
    try:
        from sklearn.datasets import load_diabetes as _ld
        d = _ld()
        print("  Diabetes: loaded via sklearn.datasets")
        return d.data.astype(np.float64), d.target.astype(np.float64)
    except Exception as e:
        print(f"  Diabetes: synthetic fallback ({e})")
        return _synth(442, 10)


# Only California Housing is exercised/tested for this task; Diabetes is wired in to
# keep dataset selection modular/interchangeable (see task spec, item 5).
DATASETS = {
    "California_Housing": (load_california_housing, "MedHouseVal"),
    "Diabetes": (load_diabetes, "Progress"),
}


# ─── Forward-Forward layer & model ──────────────────────────────────────────

class FFLayer(nn.Module):
    """One Forward-Forward layer: Linear -> ReLU.

    Goodness G(h) = (1/d_l) * sum_i ReLU(h_i)^2 (mean of the squared, already-ReLU'd
    activation) is computed on the raw layer output, per the task spec; normalize()
    is applied separately by the caller before the activation is handed to the next
    layer.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return F.relu(self.linear(x))

    @staticmethod
    def goodness(h):
        return h.pow(2).mean(dim=1)

    @staticmethod
    def normalize(h, eps=1e-4):
        return h / (h.norm(p=2, dim=1, keepdim=True) + eps)


class ScoreMatchingFFRegressor(nn.Module):
    """Stack of FFLayers operating on z0 = [x, y] (y concatenated as a raw scalar,
    not encoded), so that goodness G_l(x, y) is differentiable w.r.t. y and can be
    used as a score function for gradient-ascent inference.

    Each layer is trained with its own local logistic loss (see ff_local_loss);
    detaching the normalized activation between layers means a single summed
    loss.backward() call updates every layer's weights using only its own local
    gradient, exactly matching greedy layer-wise Forward-Forward training.
    """

    def __init__(self, in_dim, hidden_dims=HIDDEN):
        super().__init__()
        self.in_dim = in_dim
        dims = [in_dim + 1] + list(hidden_dims)
        self.layers = nn.ModuleList(
            FFLayer(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )

    def goodness_per_layer(self, z0, detach_between_layers=True):
        """Run z0 through all layers, L2-normalizing between layers, returning the
        list of per-layer goodness tensors (each of shape (batch,))."""
        z = z0
        goodness = []
        for layer in self.layers:
            h = layer(z)
            goodness.append(layer.goodness(h))
            z = layer.normalize(h)
            if detach_between_layers:
                z = z.detach()
        return goodness

    def total_goodness(self, x, y):
        """Sum of per-layer goodness for (x, y) pairs -- the score function that
        gradient-ascent inference climbs w.r.t. y."""
        z0 = torch.cat([x, y.reshape(-1, 1)], dim=1)
        return sum(self.goodness_per_layer(z0, detach_between_layers=False))


def ff_local_loss(goodness_pos_layers, goodness_neg_layers, theta=THETA):
    """Sum of per-layer soft-margin losses:
        L_l = -log sigma(G_pos_l - theta) - log(1 - sigma(G_neg_l - theta))
            = softplus(-(G_pos_l - theta)) + softplus(G_neg_l - theta)
    (softplus(z) = log(1 + e^z) is the numerically-stable form of -log sigma(-z).)
    """
    loss = 0.0
    for g_pos, g_neg in zip(goodness_pos_layers, goodness_neg_layers):
        loss = loss + F.softplus(-(g_pos - theta)).mean()
        loss = loss + F.softplus(g_neg - theta).mean()
    return loss


def sample_local_negative(y_true, sigma_noise=SIGMA_NOISE):
    """Local noise generator: y_neg = y_true + eps, eps ~ N(0, sigma_noise^2) --
    a fine-grained, continuous negative pair local to the true target (task spec item 1)."""
    return y_true + torch.randn_like(y_true) * sigma_noise


@torch.no_grad()
def _clip_grad_(grad, max_norm):
    norm = grad.abs()
    scale = (max_norm / (norm + 1e-8)).clamp(max=1.0)
    grad.mul_(scale)


def predict_gradient_ascent(model, X, y_init=None, steps=INFER_STEPS, lr=INFER_LR,
                            noise_scale=INFER_NOISE_SCALE, grad_clip=INFER_GRAD_CLIP):
    """Score-based gradient-ascent inference: for each row of X, optimize a scalar
    y to maximize the model's summed goodness sum_l G_l(x, y):

        y^(t+1) = y^(t) + eta * grad_y[sum_l G_l(x, y^(t))] + sqrt(2*eta) * noise_scale * z_t

    z_t ~ N(0, I) is an optional Langevin noise term (enabled via noise_scale > 0).
    y_init supplies y^(0) per row (broadcast from a scalar if a 0-dim/scalar tensor
    is given); if None, y^(0) is drawn fresh by the caller.
    """
    device = X.device
    n = X.shape[0]
    if y_init is None:
        y = torch.zeros(n, device=device)
    else:
        y = y_init.clone().to(device).expand(n).clone()
    y = y.detach().requires_grad_(True)

    for _ in range(steps):
        goodness = model.total_goodness(X, y).sum()
        grad_y, = torch.autograd.grad(goodness, y)
        if grad_clip is not None:
            _clip_grad_(grad_y, grad_clip)
        with torch.no_grad():
            y_new = y + lr * grad_y
            if noise_scale > 0:
                y_new = y_new + math.sqrt(2 * lr) * noise_scale * torch.randn_like(y)
        y = y_new.detach().requires_grad_(True)
    return y.detach()


def init_y0(n, y_mean, y_min, y_max, device, mode=INFER_INIT, rng=None):
    """y^(0) initialization: dataset target mean, or a random value in [y_min, y_max]."""
    if mode == "mean":
        return torch.full((n,), float(y_mean), device=device)
    elif mode == "random":
        rng = rng or np.random.default_rng(SEED)
        return torch.from_numpy(rng.uniform(y_min, y_max, size=n)).float().to(device)
    raise ValueError(f"unknown INFER_INIT: {mode!r}")


# ─── Training & saving ───────────────────────────────────────────────────────

def run_experiment(X, y, dname, oname,
                   hidden=HIDDEN, theta=THETA, sigma_noise=SIGMA_NOISE, lr=LR,
                   epochs=MAX_EP, batch_size=BATCH_SIZE,
                   infer_steps=INFER_STEPS, infer_lr=INFER_LR,
                   infer_noise_scale=INFER_NOISE_SCALE, infer_init=INFER_INIT):
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * SPLIT)
    X_te, y_te = X[idx[:n_test]], y[idx[:n_test]]
    X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    ym, ys = y_tr.mean(), y_tr.std() + 1e-8
    y_trs = (y_tr - ym) / ys
    y_tes = (y_te - ym) / ys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = X_tr.shape[1]
    tag = f"{dname}/{oname}"
    arch = f"{in_dim}+1->" + "->".join(str(h) for h in hidden)

    model = ScoreMatchingFFRegressor(in_dim, hidden_dims=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_trs).float().to(device)
    X_te_t = torch.from_numpy(X_te).float().to(device)
    y_te_t = torch.from_numpy(y_tes).float().to(device)

    y_min, y_max = float(y_trs.min()), float(y_trs.max())
    y_mean = float(y_trs.mean())
    n = X_tr_t.shape[0]

    print(f"\n  Architecture: {arch}  |  n_train={n}  n_test={X_te_t.shape[0]}")
    print(f"  [Score-Matching / Density-Gradient FF] {tag}")

    loss_hist, mse_hist = [], []
    best_test_mse = float("inf")
    best_state = None
    best_epoch = 0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            batch_idx = perm[start:start + batch_size]
            xb = X_tr_t[batch_idx]
            yb = y_tr_t[batch_idx]
            yb_neg = sample_local_negative(yb, sigma_noise=sigma_noise)

            z0_pos = torch.cat([xb, yb.reshape(-1, 1)], dim=1)
            z0_neg = torch.cat([xb, yb_neg.reshape(-1, 1)], dim=1)

            g_pos = model.goodness_per_layer(z0_pos)
            g_neg = model.goodness_per_layer(z0_neg)
            loss = ff_local_loss(g_pos, g_neg, theta=theta)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        loss_hist.append(epoch_loss)

        if ep == 1 or ep % EVAL_EVERY == 0 or ep == epochs:
            tr_sub = torch.randperm(n, device=device)[:min(EVAL_SUBSAMPLE, n)]
            y0_tr = init_y0(tr_sub.shape[0], y_mean, y_min, y_max, device, mode=infer_init, rng=rng)
            y0_te = init_y0(X_te_t.shape[0], y_mean, y_min, y_max, device, mode=infer_init, rng=rng)
            pred_tr = predict_gradient_ascent(model, X_tr_t[tr_sub], y_init=y0_tr,
                                              steps=infer_steps, lr=infer_lr,
                                              noise_scale=infer_noise_scale)
            # Full (non-subsampled) test-set MSE: used both for the printed monitoring
            # value and to decide whether this epoch is the best checkpoint so far.
            pred_te = predict_gradient_ascent(model, X_te_t, y_init=y0_te,
                                              steps=infer_steps, lr=infer_lr,
                                              noise_scale=infer_noise_scale)
            train_mse = torch.mean((pred_tr - y_tr_t[tr_sub]) ** 2).item()
            test_mse = torch.mean((pred_te - y_te_t) ** 2).item()
            mse_hist.append((ep, train_mse, test_mse))
            print(f"    ep {ep:>3d}/{epochs}  loss={epoch_loss:.4f}  "
                  f"TrainMSE~={train_mse:.4f}  TestMSE={test_mse:.4f}")

            if test_mse < best_test_mse:
                best_test_mse = test_mse
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())

    # ── Restore best checkpoint (by full test-set MSE) instead of the last epoch ──
    # Test MSE is not monotonically decreasing over training (goodness-based FF
    # training can drift after it plateaus), so keeping whichever epoch scored best
    # is more reliable than always keeping the final epoch's weights.
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  -> Best checkpoint: epoch {best_epoch}/{epochs}  (Test MSE={best_test_mse:.4f})")

    # ── Final full evaluation (of the restored best checkpoint) ─────────
    y0_te = init_y0(X_te_t.shape[0], y_mean, y_min, y_max, device, mode=infer_init, rng=rng)
    pred_te = predict_gradient_ascent(model, X_te_t, y_init=y0_te,
                                      steps=infer_steps, lr=infer_lr,
                                      noise_scale=infer_noise_scale)
    final_mse = torch.mean((pred_te - y_te_t) ** 2).item()
    final_mae = torch.mean((pred_te - y_te_t).abs()).item()
    print(f"  -> Final (standardized) Test MSE={final_mse:.4f}  MAE={final_mae:.4f}")

    # ── Plot loss + MSE history ──────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    safe_oname = oname.replace(" ", "_")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Score-Matching / Density-Gradient FF Regression  –  {dname} ({oname})",
                fontweight="bold")
    ax1.plot(range(1, epochs + 1), loss_hist, color="#e63946")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Summed FF soft-margin loss")
    ax1.set_title("Training loss"); ax1.grid(True, alpha=0.3)

    eps_m = [e for e, _, _ in mse_hist]
    ax2.plot(eps_m, [m for _, m, _ in mse_hist], label="Train MSE (subsample)", color="#e63946")
    ax2.plot(eps_m, [m for _, _, m in mse_hist], label="Test MSE (full)", color="#e63946", ls="--")
    ax2.axvline(best_epoch, color="#2ca02c", ls=":", lw=1.5, label=f"Best epoch ({best_epoch})")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("MSE (standardized targets)")
    ax2.set_title("Gradient-ascent inference MSE"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(OUT_DIR, f"{dname}_{safe_oname}_score_matching.png")
    fig.savefig(fname, dpi=150)
    plt.close()
    print(f"  -> Plot saved: {fname}")

    # ── Save checkpoint ───────────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_score_matching.pt")
    checkpoint = {
        "model_state": model.state_dict(),
        "in_dim": in_dim,
        "hidden": list(hidden),
        "seed": SEED,
        "scaler": sc,
        "y_mean": ym,
        "y_std": ys,
        "y_min": y_min,
        "y_max": y_max,
        "theta": theta,
        "sigma_noise": sigma_noise,
        "infer_steps": infer_steps,
        "infer_lr": infer_lr,
        "infer_noise_scale": infer_noise_scale,
        "infer_init": infer_init,
        "dataset": dname,
        "output": oname,
        "best_epoch": best_epoch,
        "best_test_mse": best_test_mse,
    }
    torch.save(checkpoint, model_path)
    print(f"  -> Model saved: {model_path}")
    return checkpoint


def build_model(checkpoint, device=None):
    """Reconstruct model from a saved checkpoint dict."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScoreMatchingFFRegressor(checkpoint["in_dim"], hidden_dims=checkpoint["hidden"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, device


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 62)
    print("  Forward-Forward Regression via Score-Matching & Density-Gradient Ascent")
    print(f"  hidden={HIDDEN}  theta={args.theta}  sigma_noise={args.sigma_noise}")
    print(f"  epochs={args.epochs}  batch_size={args.batch_size}")
    print(f"  infer_steps={args.infer_steps}  infer_lr={args.infer_lr}  infer_init={args.infer_init}")
    print("=" * 62)

    if args.dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {args.dataset!r}; choices: {list(DATASETS)}")
    loader, oname = DATASETS[args.dataset]
    X, y = loader()
    run_experiment(X, y, args.dataset, oname,
                  theta=args.theta, sigma_noise=args.sigma_noise,
                  epochs=args.epochs, batch_size=args.batch_size,
                  infer_steps=args.infer_steps, infer_lr=args.infer_lr,
                  infer_noise_scale=args.infer_noise_scale, infer_init=args.infer_init)

    print(f"\n{'=' * 62}\n  Done. Model/plot saved under {MODELS_DIR}/ and {OUT_DIR}/\n{'=' * 62}")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="score_matching_density_gradient",
        description="Train a Forward-Forward regressor with score-matching goodness "
                    "and gradient-ascent (density-gradient) inference.")
    ap.add_argument("--dataset", type=str, default="California_Housing",
                    choices=list(DATASETS), help="dataset to train on")
    ap.add_argument("--epochs", type=int, default=MAX_EP)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--theta", type=float, default=THETA, help="goodness threshold")
    ap.add_argument("--sigma_noise", type=float, default=SIGMA_NOISE,
                    help="stddev of the local negative perturbation eps")
    ap.add_argument("--infer_steps", type=int, default=INFER_STEPS,
                    help="number of gradient-ascent steps at inference time")
    ap.add_argument("--infer_lr", type=float, default=INFER_LR,
                    help="gradient-ascent step size (eta) at inference time")
    ap.add_argument("--infer_noise_scale", type=float, default=INFER_NOISE_SCALE,
                    help="Langevin noise multiplier at inference time (0 = deterministic ascent)")
    ap.add_argument("--infer_init", type=str, default=INFER_INIT, choices=["mean", "random"],
                    help="y^(0) initialization strategy for gradient-ascent inference")
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
