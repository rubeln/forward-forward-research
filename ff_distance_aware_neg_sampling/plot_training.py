"""plot_training.py -- train / test MSE during training of the Distance-Aware FF regressor.

Reads ``results_plots/<tag>_history.csv`` written by 2_train_ff_regression.py (no training
happens here, so a plot can be re-made or restyled any time) and writes
``results_plots/<tag>_mse.png``.

The network is trained greedily layer by layer, so there is no single global epoch. The x axis
is the running epoch over all layers (layer 1 first, then 2, ...); dotted vertical lines mark
where a layer is frozen and the next one starts. At each point a throw-away closed-form Ridge head
is fitted on the layers trained so far (earlier layers frozen, the current layer as it is at that
epoch) and its MSE on the standardized target is shown for the train and the test split. The last
point equals the final model's error. A faint line shows the layer's local goodness loss
(right axis).

Usage (from this folder):
    python3 plot_training.py                       # every results_plots/*_history.csv
    python3 plot_training.py --tag Diabetes_Progress
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "results_plots"
BLUE, GREY = "#3a86ff", "#8d99ae"


def load_history(path: str) -> dict:
    d = np.genfromtxt(path, delimiter=",", names=True)
    return {k: np.atleast_1d(d[k]) for k in d.dtype.names}


def plot_history(path: str, out_dir: str | None = None) -> str:
    """Plot one history CSV; returns the PNG path."""
    h = load_history(path)
    tag = os.path.basename(path)[: -len("_history.csv")]
    step, layer = h["step"], h["layer"].astype(int)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(step, h["train_mse"], color=BLUE, lw=1.8, label="Train MSE")
    ax.plot(step, h["test_mse"], color=BLUE, lw=1.8, ls="--", label="Test MSE")
    ax.set_yscale("log")
    ax.set_xlabel("epoch (summed over layers; greedy layer-wise training)")
    ax.set_ylabel("MSE (standardized target, Ridge readout on layers so far)")
    ax.grid(alpha=0.25)

    for l in np.unique(layer):
        s = step[layer == l]
        if l > 1:
            ax.axvline(s.min() - 0.5, color=GREY, ls=":", lw=1)
        ax.text((s.min() + s.max()) / 2, 0.98, f"layer {l}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=GREY)

    ax2 = ax.twinx()
    ax2.plot(step, h["loss"], color=GREY, lw=1, alpha=0.6, label="Goodness loss (layer-local)")
    ax2.set_ylabel("mean goodness loss of the current layer", color=GREY)
    ax2.tick_params(axis="y", colors=GREY)

    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="center right", fontsize=9)
    fig.suptitle(f"Distance-Aware FF  –  {tag.replace('_', ' ')}", fontsize=13, fontweight="bold")
    ax.set_title(f"final  Train={h['train_mse'][-1]:.4f}  Test={h['test_mse'][-1]:.4f}",
                 fontsize=9, loc="left")
    fig.tight_layout()

    out_dir = out_dir or os.path.dirname(path) or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{tag}_mse.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(tag: str | None) -> None:
    paths = ([os.path.join(OUT_DIR, f"{tag}_history.csv")] if tag
             else sorted(glob.glob(os.path.join(OUT_DIR, "*_history.csv"))))
    if not paths or not all(os.path.exists(p) for p in paths):
        raise SystemExit(f"no history found in {OUT_DIR}/ -- train first "
                         f"(python3 2_train_ff_regression.py; see --monitor_every)")
    for p in paths:
        print("saved", plot_history(p))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=None, help="dataset/output tag (default: all histories)")
    main(ap.parse_args().tag)
