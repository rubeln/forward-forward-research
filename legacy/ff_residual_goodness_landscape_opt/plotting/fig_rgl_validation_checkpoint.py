"""Figure 6: validation checkpointing curve of the cascade layers.

Left axis: validation MSE V^(l) of the raw readout against the layer's residual target (every E_val
epochs and after the last epoch). Right axis: training cross-entropy. The epoch with the lowest V^(l)
is the one the code retains; the last epoch is marked to show the overfitting that this avoids.

The default config (lr 3e-3, weight decay 1) only overfits layer 1 by ~1 %, so this figure uses
a larger learning rate and no weight decay with more epochs (see OVERFIT below).

Usage (from the repository root):  .venv/bin/python ff_residual_goodness_landscape/plotting/fig_rgl_validation_checkpoint.py
"""

import numpy as np
import matplotlib.pyplot as plt

from legacy.ff_residual_goodness_landscape_opt.plotting.common import (BLUE, CFG, FIG_W, SKY, VERMILION, TAG, load_data, save, setup_style,
                    train_cascade)

OVERFIT = dict(lr=1e-2, weight_decay=0.0, epochs=200)
CFG6 = {**CFG, **OVERFIT}


def main():
    setup_style()
    data = load_data()
    model, logs, _ = train_cascade(data, CFG6, n_layers=3, snapshot_epochs=())

    fig, axes = plt.subplots(3, 1, figsize=(FIG_W, 6.4), sharex=True)
    for level, (ax, log) in enumerate(zip(axes, logs)):
        ep, v = np.array(log.epochs), np.array(log.val_mse)
        k = int(np.argmin(v))                                  # first minimum, like the code
        ax2 = ax.twinx()
        ax2.plot(log.train_epochs, log.train_loss, color=SKY, lw=1.0,
                 label=r"training loss $\mathcal{L}^{(l)}$ (cross-entropy)")
        ax2.set_ylabel(r"training loss $\mathcal{L}^{(l)}$", color="#3b8fc4")
        ax2.grid(False)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(ep, v, "-o", color=BLUE, ms=2.5, label=r"validation MSE $V^{(l)}$")
        ax.axvline(ep[k], color="k", ls=":", lw=1.0)
        ax.plot(ep[k], v[k], "*", color="k", ms=9, zorder=5, label=r"retained (lowest $V^{(l)}$)")
        ax.plot(ep[-1], v[-1], "s", color=VERMILION, ms=5, zorder=5, label="last epoch")
        ax.annotate(f"retained (epoch {ep[k]})", (ep[k], v[k]), xytext=(10, -4),
                    textcoords="offset points", fontsize=8, va="top",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ax.set_ylabel(rf"$V^{{({level + 1})}}$ (validation MSE)")
        ax.set_title(f"({'abc'[level]}) layer {level + 1}:  $V^{{({level + 1})}}$ at last epoch = {v[-1]:.3f} "
                     f"vs. retained {v[k]:.3f}", loc="left", fontsize=9, pad=2)
        if v.max() / v.min() > 5:
            ax.set_yscale("log")
        pad = 0.12 * (v.max() - v.min())
        ax.set_ylim(v.min() - 2.2 * pad, v.max() + pad)
        if level == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
    axes[-1].set_xlabel("epoch")
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = save(fig, "fig_rgl_validation_checkpoint.pdf")

    print(f"dataset={TAG}  config: M={CFG6['n_grid']} chi={CFG6['sharpness']} E={CFG6['epochs']} "
          f"lr={CFG6['lr']} (cosine, floor 0.1) batch={CFG6['batch']} weight_decay={CFG6['weight_decay']} "
          f"hidden={CFG6['hidden']} bumps={CFG6['n_bumps']} E_val={CFG6['eval_every']} "
          f"(default config differs in lr=3e-3, wd=1, E=100)")
    for level, log in enumerate(logs):
        v = np.array(log.val_mse)
        print(f"  layer {level + 1}: retained epoch {log.best_epoch}  V={v.min():.4f}  "
              f"last-epoch V={v[-1]:.4f}  (+{100 * (v[-1] / v.min() - 1):.1f} %)  "
              f"final train CE={log.train_loss[-1]:.3f}")
    print("saved", path)


if __name__ == "__main__":
    main()
