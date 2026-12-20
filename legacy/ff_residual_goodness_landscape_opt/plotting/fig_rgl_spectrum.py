"""Figure 5: covariance spectrum of each layer's representation after training.

Dimensional-collapse check: the representation a layer hands to the next one,
layer_norm(relu(z_ctx)), is centred and its covariance eigenvalues are normalised to sum
to one. A collapsed layer shows a few large values followed by a flat tail. Prints (not part
of the figure): effective rank and the number of directions carrying 90 % and 99 % of the
variance. layer_norm subtracts the mean across units, so the all-ones direction always has
eigenvalue zero; eigenvalues below EIG_FLOOR are treated as this null direction (and any
dead-unit directions) and are not shown on the log axis.

Usage (from this folder):  ../../.venv/bin/python fig_rgl_spectrum.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from legacy.ff_residual_goodness_landscape_opt.plotting.common import BLUE, CFG, FIG_W, GREEN, ORANGE, TAG, load_data, save, setup_style, train_cascade
from legacy.ff_residual_goodness_landscape_opt.model import layer_norm


EIG_FLOOR = 1e-10        # normalised eigenvalues below this are numerical zeros


def representation(model, level, ctx):
    """Candidate-free representation that layer ``level`` hands to the next layer."""
    layer = model.layers[level]
    return layer_norm(np.maximum(0.0, model._z_ctx(layer, ctx)))


def spectrum(R):
    """Covariance eigenvalues of the rows of R, descending and normalised to sum to one."""
    lam = np.clip(np.linalg.eigvalsh(np.cov(R, rowvar=False, bias=True))[::-1], 0.0, None)
    return lam / lam.sum()


def main():
    setup_style()
    data = load_data()
    model, _, state = train_cascade(data, CFG, n_layers=len(CFG["hidden"]), snapshot_epochs=())
    spectra = [spectrum(representation(model, level, st["ctx"])) for level, st in enumerate(state)]

    for level, lam in enumerate(spectra):
        live = lam[lam > EIG_FLOOR]
        erank = np.exp(-(live * np.log(live)).sum())
        k90, k99 = (int(np.searchsorted(np.cumsum(lam), q)) + 1 for q in (0.90, 0.99))
        print(f"[spectrum] layer {level + 1} ({len(lam)} units): effective rank={erank:.2f}  "
              f"dims for 90%={k90}  99%={k99}  largest eigenvalue share={lam[0]:.3f}  "
              f"null directions={len(lam) - len(live)}")
    print(f"dataset={TAG}, config: hidden={CFG['hidden']} epochs/layer={CFG['epochs']} "
          f"batch={CFG['batch']} lr={CFG['lr']} wd={CFG['weight_decay']} bumps={CFG['n_bumps']}")

    colors = [BLUE, ORANGE, GREEN]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    for level, lam in enumerate(spectra):
        lam = lam[lam > EIG_FLOOR]
        i = np.arange(1, len(lam) + 1)
        label = f"layer {level + 1} ({CFG['hidden'][level]} units)"
        ax1.plot(i, lam, "o-", ms=3, color=colors[level], label=label)
        ax2.plot(i, np.cumsum(lam), "o-", ms=3, color=colors[level], label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel(r"eigenvalue index $k$")
    ax1.set_ylabel("Variance share per direction\n" r"$\lambda_k$ (normalized to sum 1, unitless)")
    ax1.set_title("(a) normalized covariance spectrum", loc="left", fontsize=9, pad=2)
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="lower left", frameon=False)
    ax2.set_xlabel(r"eigenvalue index $k$")
    ax2.set_ylabel("Cumulative variance share (unitless)")
    ax2.set_ylim(0, 1.02)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_title("(b) cumulative explained variance", loc="left", fontsize=9, pad=2)
    fig.tight_layout()
    print("saved", save(fig, "fig_rgl_spectrum.pdf"))


if __name__ == "__main__":
    main()
