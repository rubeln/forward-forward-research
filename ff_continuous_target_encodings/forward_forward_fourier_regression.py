"""
Forward-Forward Regression via Random Fourier Target Encodings
================================================================
Implements the algorithm described in ../.prompts/continuous_target_encodings.md:
a 1D continuous regression target y is mapped into a high-dimensional continuous
embedding phi(y) via Random Fourier Features (RFF), concatenated with the input
features x, and scored layer-by-layer with the classic Forward-Forward (Hinton)
goodness/logistic-loss rule -- no backpropagation across layers.

Pipeline (mirrors the two-file layout of regression_datasets/):
    1. FourierTargetEncoder(nn.Module): fixed (non-trainable) random projection
       y -> phi(y) in R^{d_y}.
    2. ForwardForwardFourierRegressor: a stack of FFLayer (Linear+ReLU) blocks.
       Each layer's own goodness (sum of squared activations) is pushed through a
       local logistic loss against positive ([x, phi(y_true)]) and negative
       ([x, phi(y_neg)]) pairs; activations are L2-normalized before being handed
       to the next layer (mirrors ForwardOnceRegressor's bias_norm() convention
       used elsewhere in this repo).
    3. Inference: for a test input x, scan a grid of K candidate target values and
       pick the one that maximizes the *summed* goodness across all layers.

This script trains the model on a chosen dataset and saves a checkpoint
(model + encoder buffers + scaler + target stats) to trained_models/. Companion
script predict.py loads that checkpoint and reports MAE/MSE over held-out data,
mirroring regression_datasets/predict.py's metrics_<mode>.csv convention.

Usage:
    python3 forward_forward_fourier_regression.py
    python3 forward_forward_fourier_regression.py --dataset Diabetes --epochs 40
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

D_Y = 64              # Fourier target-encoding dimension (must be even)
SIGMA_FOURIER = 1.0    # std-dev of the random Fourier frequencies B
HIDDEN = [256, 128, 64]  # FF hidden-layer widths
THETA = 2.0            # goodness threshold theta (shared across layers)
GAMMA = 1.0            # logistic-loss steepness gamma
LR = 1e-3
MAX_EP = 200
BATCH_SIZE = 128
SPLIT = 0.20
NEG_MODE = "farthest"   # "uniform": y_neg ~ U[y_min, y_max]; "perturb": y_true + noise;
                       # "farthest": grid candidate with max fingerprint distance (deterministic)
PERTURB_STD = 0.5      # stddev of the perturbation noise (standardized target units)
# NOTE: "perturb" (near-miss negatives) converges noticeably better than "uniform" in
# practice -- pure uniform negatives become trivially distinguishable from x's true
# target within a few epochs, after which the per-layer logistic loss stops providing a
# useful gradient and grid-search MSE can drift upward with further training.
# "farthest" is deterministic (no RNG): instead of a near-miss or a random draw, it
# picks whichever grid candidate's phi(y) is *provably* most distant from phi(y_true).
GRID_K = 100           # number of candidate y-values scanned at inference time
EVAL_EVERY = 10        # log/monitor MSE every N epochs (subsampled for speed)
EVAL_SUBSAMPLE = 512   # max rows used for the periodic monitoring pass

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


DATASETS = {
    "California_Housing": (load_california_housing, "MedHouseVal"),
    "Diabetes": (load_diabetes, "Progress"),
}


# ─── Random Fourier target encoder ──────────────────────────────────────────

class FourierTargetEncoder(nn.Module):
    """Maps a scalar target y to phi(y) in R^{d_y} via fixed random Fourier features:

        phi(y) = sqrt(2/d_y) * [cos(2*pi*B*y + b), sin(2*pi*B*y + b)]

    B ~ N(0, sigma_fourier^2) and b ~ Uniform(0, 2*pi) are drawn once at
    construction time and registered as (non-trainable) buffers, so they are
    saved/restored with the rest of the checkpoint via state_dict().
    """

    def __init__(self, d_y, sigma_fourier=SIGMA_FOURIER, seed=SEED):
        super().__init__()
        if d_y % 2 != 0:
            raise ValueError("d_y must be even (split evenly between cos/sin components)")
        half = d_y // 2
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(half, generator=g) * sigma_fourier
        b = torch.rand(half, generator=g) * (2 * math.pi)
        self.register_buffer("B", B)
        self.register_buffer("b", b)
        self.d_y = d_y

    def forward(self, y):
        y = y.reshape(-1, 1).to(self.B.dtype)
        proj = 2 * math.pi * y * self.B.unsqueeze(0) + self.b.unsqueeze(0)  # (N, d_y/2)
        out = torch.cat([torch.cos(proj), torch.sin(proj)], dim=1)         # (N, d_y)
        return out * math.sqrt(2.0 / self.d_y)


# ─── Forward-Forward layer & model ──────────────────────────────────────────

class FFLayer(nn.Module):
    """One Forward-Forward layer: Linear -> ReLU.

    Goodness G(h) = sum_i h_i^2 is computed on the raw (unnormalized) activation,
    per the task spec; normalize() is applied separately by the caller before the
    activation is handed to the next layer.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return F.relu(self.linear(x))

    @staticmethod
    def goodness(h):
        return h.pow(2).sum(dim=1)

    @staticmethod
    def normalize(h, eps=1e-4):
        return h / (h.norm(p=2, dim=1, keepdim=True) + eps)


class ForwardForwardFourierRegressor(nn.Module):
    """Stack of FFLayers operating on z0 = [x, phi(y)].

    Each layer is trained with its own local logistic loss (see ff_local_loss);
    detaching the normalized activation between layers means a single summed
    loss.backward() call updates every layer's weights using only its own local
    gradient, exactly matching greedy layer-wise Forward-Forward training.
    """

    def __init__(self, in_dim, d_y, hidden_dims=HIDDEN):
        super().__init__()
        self.in_dim = in_dim
        self.d_y = d_y
        dims = [in_dim + d_y] + list(hidden_dims)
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

    def total_goodness(self, z0):
        """Sum of per-layer goodness -- used to score (x, y) pairs at inference time."""
        return sum(self.goodness_per_layer(z0, detach_between_layers=False))


def ff_local_loss(goodness_pos_layers, goodness_neg_layers, theta=THETA, gamma=GAMMA):
    """Sum of per-layer logistic losses:
        L_l = softplus(-gamma * (G_pos_l - theta)) + softplus(gamma * (G_neg_l - theta))
    softplus(x) = log(1 + e^x) is numerically-stable log(1+exp(...)).
    """
    loss = 0.0
    for g_pos, g_neg in zip(goodness_pos_layers, goodness_neg_layers):
        loss = loss + F.softplus(-gamma * (g_pos - theta)).mean()
        loss = loss + F.softplus(gamma * (g_neg - theta)).mean()
    return loss


def sample_negative_targets(y_true, y_min, y_max, mode=NEG_MODE, perturb_std=PERTURB_STD,
                            encoder=None, grid_k=GRID_K):
    """Draw negative targets y_neg for each y_true in the batch.

    "uniform": y_neg ~ Uniform(y_min, y_max) (independent of y_true).
    "perturb": y_neg = y_true + noise, clamped to [y_min, y_max].
    "farthest": deterministic hard-negative mining -- scan a grid of candidates and,
    for each y_true, pick the candidate whose *encoded fingerprint* phi(y_k) is
    farthest (L2) from phi(y_true). Requires encoder since periodicity of the Fourier
    features means the farthest value in raw y-space is not necessarily the farthest
    in fingerprint space.
    """
    if mode == "uniform":
        return torch.empty_like(y_true).uniform_(y_min, y_max)
    elif mode == "perturb":
        y_neg = y_true + torch.randn_like(y_true) * perturb_std
        return y_neg.clamp(y_min, y_max)
    elif mode == "farthest":
        if encoder is None:
            raise ValueError("mode='farthest' requires encoder= to compare fingerprints")
        y_grid = torch.linspace(y_min, y_max, grid_k, device=y_true.device)
        phi_true = encoder(y_true)              # (B, d_y)
        phi_grid = encoder(y_grid)               # (K, d_y)
        dist = torch.cdist(phi_true, phi_grid)   # (B, K)
        farthest_idx = dist.argmax(dim=1)
        return y_grid[farthest_idx]
    raise ValueError(f"unknown NEG_MODE: {mode!r}")


@torch.no_grad()
def predict_grid_search(model, encoder, X, y_grid, chunk_size=1024):
    """Grid-search inference: for each row in X, evaluate every candidate in
    y_grid and pick the one maximizing summed goodness across all layers:
        y_hat = argmax_{y_k in y_grid} sum_l G_l(x, phi(y_k))
    Processed in chunks over X to bound peak memory for large N * len(y_grid).
    """
    device = X.device
    K = y_grid.shape[0]
    phi_grid = encoder(y_grid)  # (K, d_y)
    preds = []
    for start in range(0, X.shape[0], chunk_size):
        xb = X[start:start + chunk_size]
        n = xb.shape[0]
        x_rep = xb.unsqueeze(1).expand(n, K, -1).reshape(n * K, -1)
        phi_rep = phi_grid.unsqueeze(0).expand(n, K, -1).reshape(n * K, -1)
        z0 = torch.cat([x_rep, phi_rep], dim=1)
        total_goodness = model.total_goodness(z0).reshape(n, K)
        best_idx = total_goodness.argmax(dim=1)
        preds.append(y_grid[best_idx])
    return torch.cat(preds, dim=0)


# ─── Training & saving ───────────────────────────────────────────────────────

def run_experiment(X, y, dname, oname,
                   hidden=HIDDEN, d_y=D_Y, sigma_fourier=SIGMA_FOURIER,
                   theta=THETA, gamma=GAMMA, lr=LR, epochs=MAX_EP,
                   batch_size=BATCH_SIZE, neg_mode=NEG_MODE, grid_k=GRID_K):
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
    arch = f"{in_dim}+{d_y}->" + "->".join(str(h) for h in hidden)

    encoder = FourierTargetEncoder(d_y, sigma_fourier=sigma_fourier, seed=SEED).to(device)
    model = ForwardForwardFourierRegressor(in_dim, d_y, hidden_dims=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_trs).float().to(device)
    X_te_t = torch.from_numpy(X_te).float().to(device)
    y_te_t = torch.from_numpy(y_tes).float().to(device)

    y_min, y_max = float(y_trs.min()), float(y_trs.max())
    n = X_tr_t.shape[0]

    print(f"\n  Architecture: {arch}  |  n_train={n}  n_test={X_te_t.shape[0]}")
    print(f"  [Forward-Forward Fourier] {tag}")

    loss_hist, mse_hist = [], []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            batch_idx = perm[start:start + batch_size]
            xb = X_tr_t[batch_idx]
            yb = y_tr_t[batch_idx]
            yb_neg = sample_negative_targets(yb, y_min, y_max, mode=neg_mode,
                                             encoder=encoder, grid_k=grid_k)

            z0_pos = torch.cat([xb, encoder(yb)], dim=1)
            z0_neg = torch.cat([xb, encoder(yb_neg)], dim=1)

            g_pos = model.goodness_per_layer(z0_pos)
            g_neg = model.goodness_per_layer(z0_neg)
            loss = ff_local_loss(g_pos, g_neg, theta=theta, gamma=gamma)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        loss_hist.append(epoch_loss)

        if ep == 1 or ep % EVAL_EVERY == 0 or ep == epochs:
            y_grid = torch.linspace(y_min, y_max, grid_k, device=device)
            tr_sub = torch.randperm(n, device=device)[:min(EVAL_SUBSAMPLE, n)]
            pred_tr = predict_grid_search(model, encoder, X_tr_t[tr_sub], y_grid)
            # Full (non-subsampled) test-set MSE: used both for the printed monitoring
            # value and to decide whether this epoch is the best checkpoint so far.
            pred_te = predict_grid_search(model, encoder, X_te_t, y_grid)
            train_mse = torch.mean((pred_tr - y_tr_t[tr_sub]) ** 2).item()
            test_mse = torch.mean((pred_te - y_te_t) ** 2).item()
            mse_hist.append((ep, train_mse, test_mse))
            print(f"    ep {ep:>3d}/{epochs}  loss={epoch_loss:.4f}  "
                  f"TrainMSE~={train_mse:.4f}  TestMSE={test_mse:.4f}")

    # ── Final full evaluation (of the final epoch) ─────────
    y_grid = torch.linspace(y_min, y_max, grid_k, device=device)
    pred_te = predict_grid_search(model, encoder, X_te_t, y_grid)
    final_mse = torch.mean((pred_te - y_te_t) ** 2).item()
    final_mae = torch.mean((pred_te - y_te_t).abs()).item()
    print(f"  -> Final (standardized) Test MSE={final_mse:.4f}  MAE={final_mae:.4f}")

    # ── Plot loss + MSE history ──────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    safe_oname = oname.replace(" ", "_")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Forward-Forward Fourier Regression  –  {dname} ({oname})",
                fontweight="bold")
    ax1.plot(range(1, epochs + 1), loss_hist, color="#3a86ff")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Summed FF logistic loss")
    ax1.set_title("Training loss"); ax1.grid(True, alpha=0.3)

    eps_m = [e for e, _, _ in mse_hist]
    ax2.plot(eps_m, [m for _, m, _ in mse_hist], label="Train MSE (subsample)", color="#3a86ff")
    ax2.plot(eps_m, [m for _, _, m in mse_hist], label="Test MSE (full)", color="#3a86ff", ls="--")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("MSE (standardized targets)")
    ax2.set_title("Grid-search inference MSE"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(OUT_DIR, f"{dname}_{safe_oname}_ff_fourier.png")
    fig.savefig(fname, dpi=150)
    plt.close()
    print(f"  -> Plot saved: {fname}")

    # ── Save checkpoint ───────────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"{dname}_{safe_oname}_ff_fourier.pt")
    checkpoint = {
        "model_state": model.state_dict(),
        "in_dim": in_dim,
        "d_y": d_y,
        "hidden": list(hidden),
        "sigma_fourier": sigma_fourier,
        "seed": SEED,
        "encoder_state": encoder.state_dict(),
        "scaler": sc,
        "y_mean": ym,
        "y_std": ys,
        "y_min": y_min,
        "y_max": y_max,
        "theta": theta,
        "gamma": gamma,
        "grid_k": grid_k,
        "dataset": dname,
        "output": oname,
    }
    torch.save(checkpoint, model_path)
    print(f"  -> Model saved: {model_path}")
    return checkpoint


def build_model_and_encoder(checkpoint, device=None):
    """Reconstruct model + encoder from a saved checkpoint dict."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = FourierTargetEncoder(checkpoint["d_y"], sigma_fourier=checkpoint["sigma_fourier"],
                                   seed=checkpoint["seed"]).to(device)
    encoder.load_state_dict(checkpoint["encoder_state"])
    model = ForwardForwardFourierRegressor(checkpoint["in_dim"], checkpoint["d_y"],
                                           hidden_dims=checkpoint["hidden"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, encoder, device


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 62)
    print("  Forward-Forward Regression via Random Fourier Target Encodings")
    print(f"  d_y={args.d_y}  hidden={HIDDEN}  theta={args.theta}  gamma={args.gamma}")
    print(f"  epochs={args.epochs}  batch_size={args.batch_size}  neg_mode={args.neg_mode}")
    print("=" * 62)

    if args.dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {args.dataset!r}; choices: {list(DATASETS)}")
    loader, oname = DATASETS[args.dataset]
    X, y = loader()
    run_experiment(X, y, args.dataset, oname,
                  d_y=args.d_y, theta=args.theta, gamma=args.gamma,
                  epochs=args.epochs, batch_size=args.batch_size,
                  neg_mode=args.neg_mode, grid_k=args.grid_k)

    print(f"\n{'=' * 62}\n  Done. Model/plot saved under {MODELS_DIR}/ and {OUT_DIR}/\n{'=' * 62}")


def add_arguments():
    ap = argparse.ArgumentParser(
        prog="forward_forward_fourier_regression",
        description="Train a Forward-Forward regressor with Random Fourier target encodings.")
    ap.add_argument("--dataset", type=str, default="California_Housing",
                    choices=list(DATASETS), help="dataset to train on")
    ap.add_argument("--epochs", type=int, default=MAX_EP)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--d_y", type=int, default=D_Y, help="Fourier target-encoding dimension (even)")
    ap.add_argument("--theta", type=float, default=THETA, help="goodness threshold")
    ap.add_argument("--gamma", type=float, default=GAMMA, help="logistic-loss steepness")
    ap.add_argument("--grid_k", type=int, default=GRID_K, help="number of grid-search candidates at inference")
    ap.add_argument("--neg_mode", type=str, default=NEG_MODE, choices=["uniform", "perturb", "farthest"])
    return ap.parse_args()


if __name__ == "__main__":
    main(add_arguments())
