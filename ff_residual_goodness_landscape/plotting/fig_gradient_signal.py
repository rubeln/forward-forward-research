"""Figure 4: local gradient signal of one layer for one mini-batch sample, plus numerical checks.

Prints (not part of the figure):
  * sum_m d(l_i)/d(G_im) = 0 per sample (l_i: per-sample cross-entropy, G_im: goodness of candidate m),
  * closed-form weight gradient vs. the code's gradient vs. central finite differences,
  * that nothing is propagated into earlier layers (layer 1 is bit-identical with or without layer 2 trained alongside).

Usage (from the repository root):  .venv/bin/python ff_residual_goodness_landscape/plotting/fig_gradient_signal.py
"""

import matplotlib.pyplot as plt
import numpy as np
from common import (
    BLUE,
    CFG,
    FIG_W,
    ORANGE,
    SKY,
    TAG,
    VERMILION,
    load_data,
    save,
    set_weights,
    setup_style,
    train_cascade,
)

LEVEL = 0


def mean_loss(W, ctx, phi, t, chi, b=0.0):
    """Independent re-implementation of the batch-mean cross-entropy (no code from model.py)."""
    m, K = len(ctx), len(phi)
    u = np.concatenate(
        (np.repeat(ctx[:, None, :], K, axis=1), np.repeat(phi[None], m, axis=0)), axis=2
    )
    h = np.maximum(0.0, u @ W + b)
    logits = chi * (h * h).mean(axis=2)
    logits = logits - logits.max(axis=1, keepdims=True)
    log_p = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    return float(-(t * log_p).sum() / m), u, h, np.exp(log_p)


def closed_form_grad(W, u, h, p, t, chi):
    """dL/dW = 1/m sum_{i,k} chi (p_ik - t_ik) * u_ik (2 h_ik / width)^T  (Eq. rgl-grad-w)."""
    m, width = len(u), W.shape[1]
    dG = chi * (p - t) / m  # dL/dG_ik
    coef = dG[:, :, None] * (2.0 / width) * h  # dL/dz_ik
    return np.einsum("ikf,ikw->fw", u, coef)


def finite_diff(W, args, eps=1e-6):
    gW = np.zeros_like(W)
    for idx in np.ndindex(*W.shape):
        old = W[idx]
        W[idx] = old + eps
        lp = mean_loss(W, *args)[0]
        W[idx] = old - eps
        lm = mean_loss(W, *args)[0]
        W[idx] = old
        gW[idx] = (lp - lm) / (2 * eps)
    return gW


def check_detached(data):
    """Nothing is propagated into earlier layers: layer 1 ends up bit-identical whether or not layer 2 is
    trained alongside it (same data order, same RNG), and a layer's local gradient has only its own shape."""
    cfg = {**CFG, "epochs": 2}
    alone, _, _ = train_cascade(data, cfg, n_layers=1, snapshot_epochs=())
    both, _, state = train_cascade(data, cfg, n_layers=2, snapshot_epochs=())
    a, b = alone.layers[0], both.layers[0]
    same = (
        np.array_equal(a.W, b.W)
        and np.array_equal(a.b, b.b)
        and a.opt.t == b.opt.t
        and np.array_equal(a.opt.m, b.opt.m)
        and np.array_equal(a.opt.v, b.opt.v)
        and np.array_equal(a.opt_b.m, b.opt_b.m)
        and np.array_equal(a.opt_b.v, b.opt_b.v)
    )
    st, layer2 = state[1], both.layers[1]
    loss, gW, _ = both._local_step(
        layer2, st["ctx"][:8], layer2.soft_targets(st["residual"][:8])
    )
    print(
        "[detach] _local_step of layer 2 returns gradients only for layer-2 parameters: "
        f"grad_W{gW.shape} == layer-2 W{layer2.W.shape}: {gW.shape == layer2.W.shape}; "
        f"layer-1 W is {b.W.shape}"
    )
    print(
        f"[detach] layer-1 W and Adam state after simultaneous training with layer 2 are bit-identical to "
        f"training layer 1 alone: {same}  (max |dW|={np.abs(a.W - b.W).max():.1e}); "
        "context is a plain ndarray (no graph)"
    )


def main():
    setup_style()
    data = load_data()
    model, logs, _ = train_cascade(data, CFG, n_layers=1, snapshot_epochs=(1,))
    layer, log = model.layers[LEVEL], logs[0]
    set_weights(layer, log.snapshots["epoch1"])  # state after epoch 1: p still differs from varpi

    X, y = data["X_train"], data["y_train_pos"]
    idx = np.random.default_rng(0).permutation(len(X))[: CFG["batch"]]
    ctx, tgt, chi = X[idx], y[idx], CFG["sharpness"]
    t = layer.soft_targets(tgt)
    phi = layer.grid_phi
    W, b = layer.W.copy(), layer.b.copy()
    loss, u, h, p = mean_loss(W, ctx, phi, t, chi, b)
    dG = chi * (p - t)

    print(
        f"dataset={TAG} layer={LEVEL + 1}, weights after epoch 1, mini-batch of {len(idx)} training samples"
    )
    print(
        f"[sum check] max_i |sum_m dl_i/dG_im| over the batch = {np.abs(dG.sum(axis=1)).max():.3e}"
    )

    gW_cf = closed_form_grad(W, u, h, p, t, chi)
    _, gW_code, _ = model._local_step(layer, ctx, t)
    gW_fd = finite_diff(W, (ctx, phi, t, chi, b))
    d = lambda a, b: np.abs(a - b).max()  # noqa: E731
    print(f"[grad check] max |closed form - code|        = {d(gW_cf, gW_code):.3e}")
    print(
        f"[grad check] max |code - finite differences|  = {d(gW_code, gW_fd):.3e}  "
        f"(central, eps=1e-6; max |grad| = {np.abs(gW_code).max():.3e})"
    )
    print(f"[grad check] max |closed form - finite diff.| = {d(gW_cf, gW_fd):.3e}")
    check_detached(data)

    g = layer.grid
    frac = ((np.clip(tgt, g[0], g[-1]) - g[0]) / (g[1] - g[0])) % 1.0
    i = int(np.argmin(np.where((tgt > g[0]) & (tgt < g[-1]), np.abs(frac - 0.5), np.inf)))
    print(
        f"plotted sample: train index {idx[i]}, residual target t={tgt[i]:+.4f}, sum_m dl_i/dG_im = {dG[i].sum():.2e}"
    )
    print(
        f"config: M={CFG['n_grid']} chi={chi} E={CFG['epochs']} (state after epoch 1) lr={CFG['lr']} "
        f"batch={CFG['batch']} hidden={CFG['hidden']} bumps={CFG['n_bumps']}"
    )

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
    titles = (
        r"(a) softmax distribution $p^{(l)}_{i,m}$",
        r"(b) HL-Gauss soft target $\varpi^{(l)}_{i,m}$",
        r"(c) gradient $\partial \ell_i/\partial \mathcal{G}^{(l)}_{i,m}"
        r"=\chi\,(p^{(l)}_{i,m}-\varpi^{(l)}_{i,m})$",
    )
    for ax, lab in zip(axes, titles, strict=False):
        ax.axvline(
            tgt[i],
            color="k",
            ls="--",
            lw=1.0,
            label=r"residual target $t^{(l)}_i$" if lab == titles[0] else None,
        )
        ax.set_title(lab, loc="left", fontsize=9, pad=2)
    axes[0].legend(loc="upper right", frameon=False)
    fig.tight_layout()
    print("saved", save(fig, "fig_rgl_gradient_signal.pdf"))


if __name__ == "__main__":
    main()
