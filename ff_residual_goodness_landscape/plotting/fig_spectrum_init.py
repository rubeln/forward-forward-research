"""Effective rank of the RGL representations before and after layer normalization, trained and untrained.

Plotting/logging only (model and training code are untouched). For every checkpoint
``trained_models/<tag>_forward_forward[_s<seed>].pkl`` (every seed that has one; seed 42 = SEED keeps the legacy
names) the fit split ``X_train`` of the matching ``data/<tag>_ff[_s<seed>].npz`` is forwarded through

  * the trained network, and
  * the same network at its seeded initialization of that seed (``ResidualGoodnessFF`` with the same seed, layers
    added with ``init_layers`` exactly as ``train.train_one`` does it, no training),

and the effective rank (same definition as ``fig_spectrum.py``) is computed for the representation

  * after the layer normalization, ``layer_norm(abar)`` (what the next layer receives, column ``ln``), and
  * before it, the expected activation ``abar = sum_m p_m relu(z(x, v_m))`` (column ``relu``).

Output: ../../plots/ff_residual_goodness_landscape/fig_rgl_spectrum_init_summary.csv with columns
seed, dataset, layer, units, erank_ln_trained, erank_ln_init, erank_relu_trained, erank_relu_init
(one row per seed, dataset and layer).

Usage (from this folder):  ../../.venv/bin/python fig_spectrum_init.py   (any python with numpy)
"""

import csv
import os

import numpy as np

from common import CFG, OUT_DIR  # isort: skip
import fig_spectrum as fs  # noqa: E402
from model import ResidualGoodnessFF, layer_norm  # noqa: E402


def erank(R: np.ndarray) -> float:
    lam = fs.spectrum(R)
    live = lam[lam > fs.EIG_FLOOR]
    return float(np.exp(-(live * np.log(live)).sum()))


def reps(net, X):
    """(expected-activation representation, layer-normalized representation) per layer."""
    out, ctx = [], X
    for level, layer in enumerate(net.layers):
        z_ctx = net._z_ctx(layer, ctx)
        r = net.expected_activation(level, z_ctx, net.candidate_probs(level, z_ctx))
        out.append((r, layer_norm(r)))
        ctx = net.next_context(r, X)
    return out


def init_model(in_size: int, seed: int) -> ResidualGoodnessFF:
    """Same hyper-parameters as ``train.train_one`` (CFG of common.py), seeded with the seed of the run."""
    return ResidualGoodnessFF(
        in_size=in_size,
        hidden=CFG["hidden"],
        n_bumps=CFG["n_bumps"],
        n_grid=CFG["n_grid"],
        sharpness=CFG["sharpness"],
        seed=seed,
    )


def main() -> None:
    rows = []
    for tag, seeds in fs.checkpoint_seeds().items():
        for seed in seeds:
            with np.load(fs.data_path(tag, seed)) as data:
                X, y = data["X_train"], data["y_train_pos"]
            trained = fs.load_checkpoint(tag, seed)["model"]
            init = init_model(X.shape[1], seed)  # same hyper-parameters and seed as train.train_one
            init.init_layers(X, y)  # untrained network, all layers exist, no update
            rt, ri = reps(trained, X), reps(init, X)
            for level in range(len(rt)):
                rows.append(
                    {
                        "seed": seed,
                        "dataset": tag,
                        "layer": level + 1,
                        "units": rt[level][0].shape[1],
                        "erank_ln_trained": round(erank(rt[level][1]), 3),
                        "erank_ln_init": round(erank(ri[level][1]), 3),
                        "erank_relu_trained": round(erank(rt[level][0]), 3),
                        "erank_relu_init": round(erank(ri[level][0]), 3),
                    }
                )
            print(
                f"{tag} seed {seed}",
                [(r["erank_ln_init"], r["erank_ln_trained"]) for r in rows[-3:]],
            )
    if not rows:
        raise SystemExit("nothing computed: no checkpoint with a data file in trained_models/")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "fig_rgl_spectrum_init_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path), "seeds", sorted({r["seed"] for r in rows}))


if __name__ == "__main__":
    main()
