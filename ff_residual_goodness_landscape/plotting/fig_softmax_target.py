"""Figure 1: HL-Gauss target and the softmax distribution over the grid during training (layer 1, one val sample).

(a) soft target varpi (the former one-hot target as a hollow marker), (b)-(d) p(x) after initialisation, after
epoch 1 and after the last epoch, varpi as a faint outline, readout sum_m p_m v_m as a triangle.

Usage (from the repository root):  .venv/bin/python ff_residual_goodness_landscape/plotting/fig_softmax_target.py
"""

import matplotlib.pyplot as plt
import numpy as np
from common import (
    BLUE,
    CFG,
    FIG_W,
    GREEN,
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


def pick_sample(model, X_val, y_val, level=LEVEL):
    """Median-error validation sample among those whose target lies well between two grid points."""
    layer = model.layers[level]
    g = layer.grid
    pos = (np.clip(y_val, g[0], g[-1]) - g[0]) / (g[1] - g[0])
    frac = pos - np.floor(pos)
    inside = (y_val > g[0]) & (y_val < g[-1])
    cand = np.where(inside & (frac > 0.3) & (frac < 0.7))[0]
    err = np.abs(model.readout(level, model._z_ctx(layer, X_val[cand])) - y_val[cand])
    return int(cand[np.argsort(err)[len(cand) // 2]])


def main():
    setup_style()
    data = load_data()
    model, logs, state = train_cascade(data, CFG, n_layers=1, snapshot_epochs=(1,))
    log, layer = logs[0], model.layers[LEVEL]
    X_val, y_val = data["X_val"], data["y_val"]
    i = pick_sample(model, X_val, y_val)
    x, y = X_val[i : i + 1], float(y_val[i])
    g = layer.grid
    varpi = layer.soft_targets(np.array([y]))[0]

    stages = [
        ("init", "after initialization"),
        ("epoch1", "after epoch 1"),
        ("final", f"after training ($E={CFG['epochs']}$)"),
    ]
    k_near = int(np.argmin(np.abs(g - y)))  # grid value a one-hot target would use
    varpi_mean = float(varpi @ g)

    fig, axes = plt.subplots(4, 1, figsize=(FIG_W, 6.6), sharex=True)
    for ax in axes[2:]:
        ax.sharey(axes[1])
    width = 0.8 * (g[1] - g[0])

    # (a) target distribution; its scale differs from (b)-(d) because the one-hot reference has mass 1
    ax = axes[0]
    ax.bar(g, varpi, width=width, color=SKY, edgecolor=BLUE, linewidth=0.4, label=r"HL-Gauss $\varpi^{(l)}_m$")
    ax.plot(
        g[k_near], 1.0, "o", mfc="none", mec="k", ms=5, mew=0.8, clip_on=False,
        label=r"former one-hot target",
    )
    ax.axvline(y, color="k", ls="--", lw=1.0, label=r"residual target $t^{(l)}$")
    ax.plot(varpi_mean, 0.0, marker="D", ms=3, color="k", clip_on=False, label=r"$\sum_m \varpi^{(l)}_m v^{(l)}_m$")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(r"$\varpi^{(l)}_m$")
    ax.set_title("(a) HL-Gauss soft target", loc="left", fontsize=9, pad=2)
    ax.legend(loc="upper right", frameon=False, fontsize=7)

    out_rows = []
    for ax, (key, label), letter in zip(axes[1:], stages, "bcd", strict=False):
        saved = (layer.W.copy(), layer.b.copy())
        set_weights(layer, log.snapshots[key])
        z = model._z_ctx(layer, x)
        p = model.candidate_probs(LEVEL, z)[0]
        set_weights(layer, saved)
        mean = float(p @ g)
        out_rows.append((label, mean, float(p.max())))
        ax.bar(g, p, width=width, color=ORANGE, edgecolor=VERMILION, linewidth=0.4, label=r"$p^{(l)}_m(\mathbf{x})$")
        ax.bar(g, varpi, width=width, fill=False, edgecolor=BLUE, linewidth=0.6, alpha=0.5, label=r"target $\varpi^{(l)}_m$")
        ax.axvline(y, color="k", ls="--", lw=1.0)
        ax.plot(
            mean, 0.0, marker="^", ms=8, color=GREEN, mec="k", mew=0.5, clip_on=False, zorder=5,
            label=r"readout $r^{(l)}=\sum_m p^{(l)}_m v^{(l)}_m$",
        )
        ax.set_ylabel(r"$p^{(l)}_m(\mathbf{x})$")
        ax.set_title(f"({letter}) {label}", loc="left", fontsize=9, pad=2)
        if key == "init":
            ax.legend(loc="upper right", frameon=False, fontsize=7)
    axes[-1].set_xlabel(r"grid value $v^{(l)}_m$ (standardized residual)")
    axes[1].set_ylim(0, max(varpi.max(), max(r[2] for r in out_rows)) * 1.1)
    fig.tight_layout()
    path = save(fig, "fig_rgl_softmax_target.pdf")

    print(f"dataset={TAG}  layer={LEVEL + 1}  val sample index={i}  residual target t={y:+.4f}")
    print(
        f"config: M={CFG['n_grid']} chi={CFG['sharpness']} E={CFG['epochs']} lr={CFG['lr']} "
        f"(cosine decay) batch={CFG['batch']} hidden={CFG['hidden']} bumps={CFG['n_bumps']}"
    )
    print(
        f"grid range [{g[0]:+.3f}, {g[-1]:+.3f}], step={layer.step:.4f}, max HL-Gauss mass = {varpi.max():.3f}"
    )
    print(
        f"  one-hot rounding error |v_nearest-t|={abs(g[k_near] - y):.4f}  "
        f"HL-Gauss |sum varpi v - t|={abs(varpi_mean - y):.2e}"
    )
    for label, mean, pmax in out_rows:
        print(f"  {label:<40s} r={mean:+.4f}  |r-t|={abs(mean - y):.4f}  max p={pmax:.3f}")
    print("saved", path)


if __name__ == "__main__":
    main()
