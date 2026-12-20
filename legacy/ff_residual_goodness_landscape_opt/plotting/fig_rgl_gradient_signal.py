"""Figure 4: local gradient signal of one layer for one mini-batch sample, plus numerical checks.

Prints (not part of the figure):
  * sum_m d(l_i)/d(G_im) = 0 per sample (l_i: per-sample cross-entropy, G_im: goodness of candidate m),
  * closed-form weight gradient vs. the code's gradient vs. central finite differences,
  * that nothing is propagated into earlier layers (they are bit-identical after training layer 2).

Usage (from the repository root):  .venv/bin/python ff_residual_goodness_landscape/plotting/fig_rgl_gradient_signal.py
"""

import copy

import numpy as np
import matplotlib.pyplot as plt

from legacy.ff_residual_goodness_landscape_opt.plotting.common import (BLUE, CFG, FIG_W, ORANGE, SKY, VERMILION, TAG, load_data, make_model, save,
                    set_weights, setup_style, train_cascade, train_layer_logged)
from legacy.ff_residual_goodness_landscape_opt.generate_data import SEED

LEVEL = 0


def mean_loss(W, b, ctx, phi, t, chi):
    """Independent re-implementation of the batch-mean cross-entropy (no code from model.py)."""
    m, K = len(ctx), len(phi)
    u = np.concatenate((np.repeat(ctx[:, None, :], K, axis=1), np.repeat(phi[None], m, axis=0)), axis=2)
    h = np.maximum(0.0, u @ W + b)
    logits = chi * (h * h).mean(axis=2)
    logits = logits - logits.max(axis=1, keepdims=True)
    log_p = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return float(-(t * log_p).sum() / m), u, h, np.exp(log_p)


def closed_form_grad(W, b, u, h, p, t, chi):
    """dL/dW = 1/m sum_{i,k} chi (p_ik - t_ik) * u_ik (2 h_ik / width)^T  (Eq. rgl-grad-w)."""
    m, width = len(u), W.shape[1]
    dG = chi * (p - t) / m                                           # dL/dG_ik
    coef = dG[:, :, None] * (2.0 / width) * h                        # dL/dz_ik
    return np.einsum("ikf,ikw->fw", u, coef), coef.sum(axis=(0, 1))


def finite_diff(W, b, args, eps=1e-6):
    gW, gb = np.zeros_like(W), np.zeros_like(b)
    for idx in np.ndindex(*W.shape):
        old = W[idx]
        W[idx] = old + eps
        lp = mean_loss(W, b, *args)[0]
        W[idx] = old - eps
        lm = mean_loss(W, b, *args)[0]
        W[idx] = old
        gW[idx] = (lp - lm) / (2 * eps)
    for j in range(len(b)):
        old = b[j]
        b[j] = old + eps
        lp = mean_loss(W, b, *args)[0]
        b[j] = old - eps
        lm = mean_loss(W, b, *args)[0]
        b[j] = old
        gb[j] = (lp - lm) / (2 * eps)
    return gW, gb


def check_detached(data):
    cfg = {**CFG, "epochs": 2}
    model, _, state = train_cascade(data, cfg, n_layers=2, snapshot_epochs=())
    # layer 2 was trained inside train_cascade; retrain it once more and compare layer 1 before/after
    l0 = model.layers[0]
    before = (l0.W.copy(), l0.b.copy(), l0.opt_W.t, l0.opt_W.m.copy(), l0.opt_W.v.copy())
    st = state[1]
    train_layer_logged(model, 1, st["ctx"], st["residual"], cfg["lr"], 2, cfg["batch"],
                       np.random.default_rng(1))
    same = (np.array_equal(before[0], l0.W) and np.array_equal(before[1], l0.b)
            and before[2] == l0.opt_W.t and np.array_equal(before[3], l0.opt_W.m)
            and np.array_equal(before[4], l0.opt_W.v))
    layer1 = model.layers[1]
    loss, gW, gb, _ = model._local_step(layer1, st["ctx"][:8], layer1.two_hot(st["residual"][:8]))
    print("[detach] _local_step of layer 2 returns gradients only for layer-2 parameters: "
          f"grad_W{gW.shape} == layer-2 W{layer1.W.shape}: {gW.shape == layer1.W.shape}; "
          f"layer-1 W is {l0.W.shape}")
    print(f"[detach] layer-1 W, b and Adam state unchanged after training layer 2: {same}  "
          f"(max |dW|={np.abs(before[0] - l0.W).max():.1e}); context is a plain ndarray (no graph)")


def main():
    setup_style()
    data = load_data()
    model, logs, _ = train_cascade(data, CFG, n_layers=1, snapshot_epochs=(1,))
    layer, log = model.layers[LEVEL], logs[0]
    set_weights(layer, log.snapshots["epoch1"])       # state after epoch 1: p still differs from varpi

    X, y = data["X_train"], data["y_train_pos"]
    idx = np.random.default_rng(0).permutation(len(X))[:CFG["batch"]]
    ctx, tgt, chi = X[idx], y[idx], CFG["sharpness"]
    t = layer.two_hot(tgt)
    phi = layer.grid_phi
    W, b = layer.W.copy(), layer.b.copy()
    loss, u, h, p = mean_loss(W, b, ctx, phi, t, chi)
    dG = chi * (p - t)

    print(f"dataset={TAG} layer={LEVEL + 1}, weights after epoch 1, mini-batch of {len(idx)} training samples")
    print(f"[sum check] max_i |sum_m dl_i/dG_im| over the batch = {np.abs(dG.sum(axis=1)).max():.3e}")

    gW_cf, gb_cf = closed_form_grad(W, b, u, h, p, t, chi)
    _, gW_code, gb_code, _ = model._local_step(layer, ctx, t)
    gW_fd, gb_fd = finite_diff(W, b, (ctx, phi, t, chi))
    d = lambda a, b_, c, d_: max(np.abs(a - b_).max(), np.abs(c - d_).max())
    print(f"[grad check] max |closed form - code|        = {d(gW_cf, gW_code, gb_cf, gb_code):.3e}")
    print(f"[grad check] max |code - finite differences|  = {d(gW_code, gW_fd, gb_code, gb_fd):.3e}  "
          f"(central, eps=1e-6; max |grad| = {np.abs(gW_code).max():.3e})")
    print(f"[grad check] max |closed form - finite diff.| = {d(gW_cf, gW_fd, gb_cf, gb_fd):.3e}")
    check_detached(data)

    g = layer.grid
    frac = ((np.clip(tgt, g[0], g[-1]) - g[0]) / (g[1] - g[0])) % 1.0
    i = int(np.argmin(np.where((tgt > g[0]) & (tgt < g[-1]), np.abs(frac - 0.5), np.inf)))
    print(f"plotted sample: train index {idx[i]}, residual target t={tgt[i]:+.4f}, sum_m dl_i/dG_im = {dG[i].sum():.2e}")
    print(f"config: M={CFG['n_grid']} chi={chi} E={CFG['epochs']} (state after epoch 1) lr={CFG['lr']} "
          f"batch={CFG['batch']} wd={CFG['weight_decay']} hidden={CFG['hidden']} bumps={CFG['n_bumps']}")

    width = 0.8 * (g[1] - g[0])
    fig, axes = plt.subplots(3, 1, figsize=(FIG_W, 5.4), sharex=True)
    axes[0].bar(g, p[i], width=width, color=ORANGE, edgecolor=VERMILION, linewidth=0.4)
    axes[0].set_ylabel(r"$p^{(l)}_{i,m}$")
    axes[1].bar(g, t[i], width=width, color=SKY, edgecolor=BLUE, linewidth=0.4)
    axes[1].set_ylabel(r"$\varpi^{(l)}_{i,m}$")
    colors = np.where(dG[i] >= 0, VERMILION, BLUE)
    axes[2].bar(g, dG[i], width=width, color=colors, linewidth=0)
    axes[2].axhline(0, color="k", lw=0.6)
    axes[2].set_ylabel(r"$\dfrac{\partial \ell_i}{\partial \mathcal{G}^{(l)}_{i,m}}$")
    axes[2].set_xlabel(r"grid value $v^{(l)}_m$ (standardized residual)")
    titles = (r"(a) softmax distribution $p^{(l)}_{i,m}$", r"(b) two-hot target $\varpi^{(l)}_{i,m}$",
              r"(c) gradient $\partial \ell_i/\partial \mathcal{G}^{(l)}_{i,m}"
              r"=\chi\,(p^{(l)}_{i,m}-\varpi^{(l)}_{i,m})$")
    for ax, lab in zip(axes, titles):
        ax.axvline(tgt[i], color="k", ls="--", lw=1.0,
                   label=r"residual target $t^{(l)}_i$" if lab == titles[0] else None)
        ax.set_title(lab, loc="left", fontsize=9, pad=2)
    axes[0].legend(loc="upper right", frameon=False)
    fig.tight_layout()
    print("saved", save(fig, "fig_rgl_gradient_signal.pdf"))


if __name__ == "__main__":
    main()
