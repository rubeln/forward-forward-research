"""Error over layers of the progressive residual regressors, Forward-Once and Adam (fit / test).

Loads the checkpoints ``trained_models/<dname>_<oname>_forward_forward.pkl`` (the Forward-Once model; the
training script writes it under this name) and ``trained_models/<dname>_<oname>_adam.pkl`` (no training) and
forwards the standardised split of the training run (seeded 80/20 split, scaling as in run_experiment).
Every hidden layer has its own linear head and the prediction is the sum of the heads, so the error at
layer l is the MSE of the cascade truncated after layer l. Layer 0 is the training mean (the MSE before any
layer contributed), and the last point is the network's own prediction.

Caveat: run_experiment keeps the epoch with the lowest TEST MSE (there is no validation split), so the
test curves are optimistically biased; the fit curves are not.

Usage (from this folder):  ../.venv/bin/python fig_layer_error.py [--datasets Diabetes,Airfoil]
Output: ../plots/layer_error_fo_progressive_residual_regression/<dname>_<oname>.pdf, collective_<method>.pdf,
overlay_<method>.pdf and summary.csv
Datasets / outputs without a checkpoint in trained_models/ are skipped.
"""

import argparse
import csv
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import StandardScaler

# The checkpoints were pickled from forward_progr_res_reg.py run as __main__, so pickle resolves the classes
# from this module's globals (fo_basic/fig_layer_error.py relies on the same mechanism).
from legacy.fo_progressive_residual_regression.forward_progr_res_reg import (
    SEED, SPLIT, AdamRegressor, ForwardOnceRegressor,
    load_airfoil, load_appliances_energy, load_auto_mpg, load_bike_sharing, load_california_housing,
    load_concrete, load_diabetes, load_energy_efficiency, load_machine_tool_wear, load_superconductivity,
    load_uji_indoor_loc, load_wine_quality, uji_test)

MODELS_DIR = "trained_models"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plots",
                       "layer_error_fo_progressive_residual_regression")
# (method key, checkpoint suffix written by forward_progr_res_reg.py, label, colour); Okabe-Ito as in fo_basic
METHODS = (("forward_once", "forward_forward", "Forward-Once", "#0072B2"), ("adam", "adam", "Adam", "#E69F00"))
SPLITS = (("fit", "-", "o"), ("test", "--", "s"))
# Same datasets / outputs as forward_progr_res_reg.main
DATASETS = [
    ("Diabetes", load_diabetes, ["Progress"]),
    ("Energy_Efficiency", load_energy_efficiency, ["Heating_Load", "Cooling_Load"]),
    ("Superconductivity", load_superconductivity, ["Critical_Temp"]),
    ("Concrete", load_concrete, ["Compressive_Strength"]),
    ("Airfoil", load_airfoil, ["Sound_Pressure"]),
    ("Wine_Quality", load_wine_quality, ["Quality"]),
    ("Bike_Sharing", load_bike_sharing, ["Count"]),
    ("Auto_MPG", load_auto_mpg, ["MPG"]),
    ("Appliances_Energy", load_appliances_energy, ["Appliances"]),
    ("Machine_Tool_Wear", load_machine_tool_wear, ["Vb"]),
    ("UJIIndoorLoc", load_uji_indoor_loc, ["Longitude", "Latitude"]),
    ("California_Housing", load_california_housing, ["MedHouseVal"]),
]
FIG_W = 6.3
COLLECTIVE_W = 7.0
COLLECTIVE_COLS = 3
# Dataviz categorical slots (light mode) + 6 extra hues; each dataset also gets its own marker shape
OVERLAY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
                  "#0f8b8d", "#3d5a9e", "#8a9a1b", "#9b2254", "#8e4fa8", "#b5651d"]
OVERLAY_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "8", "d"]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42,
    })


def load_checkpoint(tag: str, suffix: str):
    path = os.path.join(MODELS_DIR, f"{tag}_{suffix}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def fit_test(X, y, test=None) -> dict:
    """The fit / test split of run_experiment: seeded 80/20, features and target standardised on the fit split.
    With ``test`` (UJIIndoorLoc): trainingData.csv is the fit split, validationData.csv the test split, and the
    target is min-max scaled to [0, 1] on the fit split."""
    if test is None:
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(X))
        n_test = int(len(X) * SPLIT)
        X_te, y_te = X[idx[:n_test]], y[idx[:n_test]]
        X_tr, y_tr = X[idx[n_test:]], y[idx[n_test:]]
    else:
        X_tr, y_tr = X, y
        X_te, y_te = test
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    if test is None:
        ym = y_tr.mean()
        ys = y_tr.std() + 1e-8
    else:
        ym = y_tr.min()
        ys = y_tr.max() - y_tr.min() + 1e-8
    return {"fit": (X_tr, (y_tr - ym) / ys), "test": (X_te, (y_te - ym) / ys)}


def local_predictions(model, X) -> np.ndarray:
    """(n, layers) array: the local head prediction of every layer for every row of X."""
    return np.array([[float(np.ravel(v)[0]) for v in model._forward(x)[-1]] for x in X])


def layer_profile(model, X, y) -> np.ndarray:
    """MSE of the cascade truncated after layer 0..L (index 0 = the zero prediction = training mean)."""
    heads = local_predictions(model, X)
    for i in range(5):   # the full cascade must reproduce the model's own prediction
        assert np.isclose(model.predict(X[i]), heads[i].sum()), i
    truncated = np.cumsum(heads, axis=1)
    return np.concatenate(([float(np.mean(y ** 2))], np.mean((truncated - y[:, None]) ** 2, axis=0)))


def run(dname, oname, X_all, y_all) -> list:
    """Plot one dataset/output (both methods); return one summary row per (method, split, layer)."""
    tag = f"{dname}_{oname.replace(' ', '_')}"
    models = {mode: load_checkpoint(tag, suffix) for mode, suffix, _, _ in METHODS}
    if not any(models.values()):
        print(f"[skip] {tag}: no checkpoints in {MODELS_DIR}/")
        return []
    splits = fit_test(X_all, y_all, test=uji_test(dname, oname))
    print(f"\ndataset={tag}  " + "  ".join(f"n_{k}={len(v[0])}" for k, v in splits.items()))

    fig, ax = plt.subplots(figsize=(FIG_W, 2.9))
    rows = []
    for mode, _, name, color in METHODS:
        net = models[mode]
        if net is None:
            print(f"[warn] {tag}: no {mode} checkpoint")
            continue
        for split, ls, marker in SPLITS:
            X, y = splits[split]
            mse = layer_profile(net, X, y)
            ax.plot(np.arange(len(mse)), mse, color=color, ls=ls, marker=marker, ms=3, label=f"{name} {split}")
            for layer, v in enumerate(mse):
                rows.append(dict(method=mode, dataset=tag, split=split, layer=layer, mse=round(float(v), 5)))
            print(f"[{mode:>12}/{split:>4}] MSE per layer 0..{net.nh}: " + "  ".join(f"{v:.4f}" for v in mse))
    ax.set_yscale("log")
    ax.set_xlabel("layers in the cascade (0 = training mean)")
    ax.set_ylabel("MSE (standardised target)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"{tag.replace('_', ' ')}: error over layers", loc="left", fontsize=9, pad=2)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))
    return rows


def plot_overview(rows, mode, name, color) -> None:
    """Collective: one panel per dataset with its absolute MSE per layer. Overlay: every dataset on one axis,
    relative to its own layer-0 error (fit solid, test dashed)."""
    mrows = [r for r in rows if r["method"] == mode]
    if not mrows:
        return
    tags = list(dict.fromkeys(r["dataset"] for r in mrows))
    series = {(tag, split): np.array([r["mse"] for r in mrows if r["dataset"] == tag and r["split"] == split])
              for tag in tags for split, _, _ in SPLITS}
    x = np.arange(len(series[tags[0], "fit"]))
    os.makedirs(OUT_DIR, exist_ok=True)

    nrow = -(-len(tags) // COLLECTIVE_COLS)
    fig, axes = plt.subplots(nrow, COLLECTIVE_COLS, figsize=(COLLECTIVE_W, 1.9 * nrow + 0.5), squeeze=False)
    for ax, tag in zip(axes.flat, tags):
        for split, ls, marker in SPLITS:
            ax.plot(x, series[tag, split], color=color, ls=ls, marker=marker, ms=2.5, label=split)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(tag.replace("_", " "), fontsize=7, pad=2)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(tags):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("MSE (std. target)", fontsize=7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{name} (progressive): error over layers, all datasets (layer 0 = training mean)",
                 fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(OUT_DIR, f"collective_{mode}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))

    assert len(tags) <= len(OVERLAY_COLORS), "not enough overlay colours"
    rel = {k: v / v[0] for k, v in series.items()}
    fig, ax = plt.subplots(figsize=(COLLECTIVE_W, 3.6))
    for line_color, marker, tag in zip(OVERLAY_COLORS, OVERLAY_MARKERS, tags):
        for split, ls in (("fit", "-"), ("test", "--")):
            ax.plot(x, rel[tag, split], color=line_color, ls=ls, marker=marker, ms=3,
                    label=tag.replace("_", " ") if split == "fit" else None)
    allv = np.concatenate(list(rel.values()))
    ax.axhline(1.0, color="0.5", lw=0.6, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(allv.min() / 1.3, allv.max() * 1.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("layers in the cascade (0 = training mean)")
    ax.set_ylabel("MSE relative to layer 0 (layer 0 = 1)")
    ax.set_title(f"{name} (progressive): relative error over layers, all datasets", loc="left", fontsize=8, pad=2)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--")]
    labels += ["fit", "test"]
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6.5)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"overlay_{mode}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.normpath(path))


def main(wanted) -> None:
    setup_style()
    rows = []
    for dname, loader, onames in DATASETS:
        if wanted and dname not in wanted:
            continue
        X, Y = loader()
        for oi, oname in enumerate(onames):
            rows += run(dname, oname, X, Y[:, oi] if Y.ndim == 2 else Y)
    if not rows:
        raise SystemExit("nothing plotted: no matching dataset with checkpoints")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.normpath(path))
    for mode, _, name, color in METHODS:
        plot_overview(rows, mode, name, color)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", type=str, default=None,
                    help="comma-separated dataset names (default: all)")
    args = ap.parse_args()
    main({d.strip() for d in args.datasets.split(",")} if args.datasets else None)
