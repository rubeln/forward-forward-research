"""Effective rank of the RGL representations before and after layer normalization, trained and untrained.

Plotting/logging only (model and training code are untouched). For every checkpoint
``trained_models/<tag>_forward_forward.pkl`` (base seed) the fit split ``X_train`` is forwarded through

  * the trained network, and
  * the same network at its seeded initialization (``ResidualGoodnessFF`` with the same seed, layers added with
    ``init_layers`` exactly as ``train.train_one`` does it, no training),

and the effective rank (same definition as ``fig_spectrum.py``) is computed for the representation

  * after the layer normalization, ``layer_norm(relu(z_ctx))`` (what the next layer receives, column ``ln``), and
  * before it, ``relu(z_ctx)`` (column ``relu``).

Output: ../../plots/ff_residual_goodness_landscape/fig_rgl_spectrum_init_summary.csv with columns
dataset, layer, units, erank_ln_trained, erank_ln_init, erank_relu_trained, erank_relu_init.

Usage (from this folder):  ../../.venv/bin/python fig_spectrum_init.py   (any python with numpy)
"""

import csv
import glob
import os

import numpy as np
from common import OUT_DIR, SEED, load_data, make_model  # isort: skip
import fig_spectrum as fs  # noqa: E402
from model import layer_norm  # noqa: E402


def erank(R: np.ndarray) -> float:
    lam = fs.spectrum(R)
    live = lam[lam > fs.EIG_FLOOR]
    return float(np.exp(-(live * np.log(live)).sum()))


def reps(net, X):
    """(relu representation, layer-normalized representation) per layer."""
    out, ctx = [], X
    for layer in net.layers:
        z_ctx = net._z_ctx(layer, ctx)
        r = np.maximum(0.0, z_ctx)
        out.append((r, layer_norm(r)))
        ctx = net.next_context(z_ctx, X)
    return out


def main() -> None:
    tags = [
        os.path.basename(p)[: -len(f"_{fs.MODE}.pkl")]
        for p in sorted(glob.glob(os.path.join(fs.MODELS_DIR, f"*_{fs.MODE}.pkl")))
    ]
    rows = []
    for tag in tags:
        data = load_data(tag)
        X, y = data["X_train"], data["y_train_pos"]
        trained = fs.load_checkpoint(tag)["model"]
        init = make_model(data)  # same hyper-parameters and seed as train.train_one
        init.init_layers(X, y)  # untrained network, all layers exist, no update
        rt, ri = reps(trained, X), reps(init, X)
        for level in range(len(rt)):
            rows.append(
                {
                    "dataset": tag,
                    "layer": level + 1,
                    "units": rt[level][0].shape[1],
                    "erank_ln_trained": round(erank(rt[level][1]), 3),
                    "erank_ln_init": round(erank(ri[level][1]), 3),
                    "erank_relu_trained": round(erank(rt[level][0]), 3),
                    "erank_relu_init": round(erank(ri[level][0]), 3),
                }
            )
        print(tag, [(r["erank_ln_init"], r["erank_ln_trained"]) for r in rows[-3:]])
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "fig_rgl_spectrum_init_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path), "seed", SEED)


if __name__ == "__main__":
    main()
