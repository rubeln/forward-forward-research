"""Error over layers of the Distance-Aware Forward-Forward regressor (train / test).

Loads the trained model ``models/<tag>_ff_distance_aware.npz`` and the standardised split
``data/<tag>_ff.npz`` written by 1_generate_ff_data.py (no training). The network has no
prediction head on a single layer: its Ridge head reads the concatenation of all layers. So the
error at layer l is measured with a Ridge probe on the raw activations of that layer alone (label
slot zero-padded, same closed-form fit and lambda as the model's own head, fitted on the training
split), and the last point is the network's own prediction from the concatenation of all layers.
Layer "input" is the same probe on the raw standardised features. MSE is on the standardised target.

Usage (from this folder):  ../.venv/bin/python fig_layer_error.py [--tag Diabetes_Progress]
Output: ../plots/layer_error_ffda/<tag>.pdf and summary.csv
"""

import argparse
import csv
import glob
import importlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

train = importlib.import_module("2_train_ff_regression")

METHOD = "ff_distance_aware"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots", "layer_error_ffda")
# Okabe-Ito palette, as in the other thesis figures
BLUE = "#0072B2"
FIG_W = 6.3


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42,
    })


def load_trained(tag: str, in_size: int) -> train.DistanceAwareFFRegressor:
    with np.load(os.path.join(train.MODELS_DIR, f"{tag}_ff_distance_aware.npz")) as m:
        model = train.DistanceAwareFFRegressor(int(m["in_size"]), hidden=[int(h) for h in m["hidden"]],
                                               theta=float(m["theta"]))
        model.W = [m[f"W_{l}"] for l in range(len(model.hidden))]
        model.w_readout = m["w_readout"]
    assert model.in_size == in_size
    return model


def probe(F_tr, y_tr, F_te, y_te):
    """Train / test MSE of the model's own Ridge fit from features F to the target."""
    w = train._ridge_fit(F_tr, y_tr, train.RIDGE_LAMBDA)
    return (float(np.mean((train._ridge_predict(F_tr, w) - y_tr) ** 2)),
            float(np.mean((train._ridge_predict(F_te, w) - y_te) ** 2)))


def run(tag: str) -> list:
    """Plot one dataset/output; return one summary row per layer."""
    with np.load(os.path.join(train.DATA_DIR, f"{tag}_ff.npz")) as d:
        X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train_pos"], d["X_test"], d["y_test"]
    model = load_trained(tag, X_tr.shape[1])
    acts_tr, acts_te = model.forward_layers_readout(X_tr), model.forward_layers_readout(X_te)
    check = model.predict(X_tr[:5])
    assert np.allclose(check, train._ridge_predict(np.concatenate([a[:5] for a in acts_tr], axis=1),
                                                   model.w_readout))

    labels = ["input"] + [f"layer {l + 1}" for l in range(len(acts_tr))] + ["output"]
    prof = [probe(X_tr, y_tr, X_te, y_te)]
    prof += [probe(a, y_tr, b, y_te) for a, b in zip(acts_tr, acts_te)]
    prof.append((float(np.mean((model.predict(X_tr) - y_tr) ** 2)),
                 float(np.mean((model.predict(X_te) - y_te) ** 2))))

    print(f"\ndataset={tag}  n_train={len(X_tr)}  n_test={len(X_te)}  in_size={X_tr.shape[1]}  "
          f"hidden={model.hidden}")
    rows = []
    for lab, (tr, te) in zip(labels, prof):
        rows.append(dict(method=METHOD, dataset=tag, layer=lab, train_mse=round(tr, 5), test_mse=round(te, 5)))
        print(f"{lab:>8}: train MSE={tr:.4f}  test MSE={te:.4f}")

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    x = np.arange(len(prof))
    ax.plot(x, [p[0] for p in prof], color=BLUE, ls="-", marker="o", ms=3, label="train")
    ax.plot(x, [p[1] for p in prof], color=BLUE, ls="--", marker="s", ms=3, label="test")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("MSE (standardised target)")
    ax.set_title(f"{tag.replace('_', ' ')}: error over layers (Ridge probe; last point = network output)",
                 loc="left", fontsize=9, pad=2)
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


def main(tag) -> None:
    setup_style()
    tags = ([tag] if tag else
            [os.path.basename(p)[: -len("_ff_distance_aware.npz")]
             for p in sorted(glob.glob(os.path.join(train.MODELS_DIR, "*_ff_distance_aware.npz")))])
    rows = [r for t in tags for r in run(t)]
    if not rows:
        raise SystemExit("no trained model found")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=None, help="dataset/output tag (default: all trained models)")
    main(ap.parse_args().tag)
