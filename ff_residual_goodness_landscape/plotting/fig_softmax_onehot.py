"""Figure 1: softmax distribution over the grid vs. the one-hot target (layer 1, one val sample).

Usage (from the repository root):  .venv/bin/python ff_residual_goodness_landscape/plotting/fig_softmax_onehot.py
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
    varpi = np.zeros(len(g))
    varpi[layer.nearest(np.array([y]))[0]] = 1.0

    stages = [
        ("init", "after initialization"),
        ("epoch1", "after epoch 1"),
        ("final", f"after training ($E={CFG['epochs']}$)"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(FIG_W, 6.6), sharex=True, sharey=True)
    width = 0.8 * (g[1] - g[0])

    ax = axes[0]
    ax.bar(g, varpi, width=width, color=SKY, edgecolor=BLUE, linewidth=0.4)
    ax.axvline(y, color="k", ls="--", lw=1.0, label=r"residual target $t^{(l)}$")
    ax.set_ylabel(r"$\varpi^{(l)}_m$")
    ax.set_title("(a) one-hot target (nearest grid value)", loc="left", fontsize=9, pad=2)
    ax.legend(loc="upper right", frameon=False)

    out_rows = []
    for ax, (key, label), letter in zip(axes[1:], stages, "bcd", strict=False):
        saved = layer.W.copy()
        set_weights(layer, log.snapshots[key])
        z = model._z_ctx(layer, x)
        p = model.candidate_probs(LEVEL, z)[0]
        set_weights(layer, saved)
        mean = float(p @ g)
        out_rows.append((label, mean, float(p.max())))
        ax.bar(g, p, width=width, color=ORANGE, edgecolor=VERMILION, linewidth=0.4)
        ax.axvline(y, color="k", ls="--", lw=1.0)
        ax.axvline(
            mean,
            color=GREEN,
            ls="-",
            lw=1.4,
            label=r"local prediction $r^{(l)}$ (mean of $v^{(l)}_m$ under $p^{(l)}_m$)",
        )
        ax.set_ylabel(r"$p^{(l)}_m(\mathbf{x})$")
        ax.set_title(f"({letter}) {label}", loc="left", fontsize=9, pad=2)
        if key == "init":
            ax.legend(loc="upper right", frameon=False)
    axes[-1].set_xlabel(r"grid value $v^{(l)}_m$ (standardized residual)")
    ymax = max(varpi.max(), max(r[2] for r in out_rows)) * 1.1
    axes[0].set_ylim(0, ymax)
    fig.tight_layout()
    path = save(fig, "fig_rgl_softmax_onehot.pdf")

    print(f"dataset={TAG}  layer={LEVEL + 1}  val sample index={i}  residual target t={y:+.4f}")
    print(
        f"config: M={CFG['n_grid']} chi={CFG['sharpness']} E={CFG['epochs']} lr={CFG['lr']} "
        f"(constant) batch={CFG['batch']} hidden={CFG['hidden']} bumps={CFG['n_bumps']}"
    )
    print(
        f"grid range [{g[0]:+.3f}, {g[-1]:+.3f}], one-hot target at v={g[varpi > 0]} = {varpi[varpi > 0]}"
    )
    for label, mean, pmax in out_rows:
        print(f"  {label:<40s} r={mean:+.4f}  |r-t|={abs(mean - y):.4f}  max p={pmax:.3f}")
    print("saved", path)


if __name__ == "__main__":
    main()
