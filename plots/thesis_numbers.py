"""Numbers and summary CSVs for Chapter 4/5 of the thesis (no training, reads the unified export only).

Reads ``plots/summary/{per_seed,sigma_train,summary}.csv`` written by ``plots/export_summary.py`` (run it first; it
validates the per-seed metrics files - every seed that all methods were trained with, no NaN - converts RMSE/MAE to the standardised scale
(nRMSE = RMSE / sigma_train of that seed's split; UJIIndoorLoc: error is error / training RANGE ->
nRMSE = RMSE_01 * range / sigma_train) and collects the cost columns).  This script no longer opens a metrics or
performance file itself, so all tables share one set of numbers.  It writes

    <OUT>/summary/nrmse_per_seed.csv        long format, one row per method/target/seed
    <OUT>/summary/nrmse_summary.csv         mean/std over seeds per method/target (nRMSE, nMAE, MSE)
    <OUT>/summary/aggregates.csv            Mean nRMSE, Rel. MSE etc. per method
    <OUT>/summary/steps.csv                 step table (geo mean, median, count)
    <OUT>/summary/sigma_train.csv           sigma_train per target/seed (+ range for UJIIndoorLoc)
    report.txt                              everything the text needs, printed

Usage:  ~/ff-venv/bin/python plots/thesis_numbers.py <OUT_DIR>   (OUT_DIR = thesis/latex/tex/img/comparisons)
"""

import csv
import math
import os
import statistics as st
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "plots", "thesis_out")
SUMMARY = os.path.join(OUT, "summary")
os.makedirs(SUMMARY, exist_ok=True)

SEED = 42  # base seed: its files have no ``_s<seed>`` suffix
METHODS = ["Adam-Base", "FF-Base", "FF-RCT", "FF-RGL"]
TARGETS = [  # (tag, label)
    ("California_Housing_MedHouseVal", "California Housing"),
    ("Diabetes_Progress", "Diabetes"),
    ("Energy_Efficiency_Heating_Load", "Energy Eff. (heating)"),
    ("Energy_Efficiency_Cooling_Load", "Energy Eff. (cooling)"),
    ("Superconductivity_Critical_Temp", "Superconductivity"),
    ("Concrete_Compressive_Strength", "Concrete"),
    ("Airfoil_Sound_Pressure", "Airfoil"),
    ("Wine_Quality_Quality", "Wine Quality"),
    ("Bike_Sharing_Count", "Bike Sharing"),
    ("Auto_MPG_MPG", "Auto MPG"),
    ("Appliances_Energy_Appliances", "Appliances Energy"),
    ("Machine_Tool_Wear_Vb", "Machine Tool Wear"),
    ("UJIIndoorLoc_Longitude", "UJIIndoorLoc (long.)"),
    ("UJIIndoorLoc_Latitude", "UJIIndoorLoc (lat.)"),
]
RGL_DATA = os.path.join(ROOT, "ff_residual_goodness_landscape", "data")

rep = []


def P(*a):
    s = " ".join(str(x) for x in a)
    rep.append(s)
    print(s)


def gmean(v):
    return math.exp(sum(math.log(x) for x in v) / len(v))


# ── everything below comes from the unified export (plots/export_summary.py) ─────────────────────────────
# The conversion (sigma_train, nRMSE, nMAE, MSE), the seed validation and the cost columns are done once there;
# this script only reads ``summary/per_seed.csv``, ``summary/sigma_train.csv`` and ``summary/summary.csv``.
EXPORT = os.path.join(ROOT, "plots", "summary")
for _f in ("per_seed.csv", "sigma_train.csv", "summary.csv"):
    if not os.path.exists(os.path.join(EXPORT, _f)):
        sys.exit(f"{os.path.join(EXPORT, _f)} is missing - run  python plots/export_summary.py  first")
export_per_seed = pd.read_csv(os.path.join(EXPORT, "per_seed.csv"))
export_sigma = pd.read_csv(os.path.join(EXPORT, "sigma_train.csv"))
# every seed that all methods were trained with (chosen by export_summary.py --seeds auto; same for every table)
SEEDS = sorted({int(s) for s in export_sigma.seed})
print("seeds (all methods trained with them):", SEEDS)
export_summary = pd.read_csv(os.path.join(EXPORT, "summary.csv"))

# ── sigma_train per target and seed ─────────────────────────────────────────
sigma = {  # (tag, seed) -> sigma_train in the original unit (UJI: std in metres)
    (r.target, int(r.seed)): float(r.sigma_train_original_unit) for r in export_sigma.itertuples()
}
uji_range = {  # range of the UJI training targets (file errors are divided by it)
    r.target: float(r.range_original_unit)
    for r in export_sigma.itertuples()
    if r.target.startswith("UJI") and int(r.seed) == SEEDS[0]
}
export_sigma.to_csv(os.path.join(SUMMARY, "sigma_train.csv"), index=False)

# ── per-seed metrics ────────────────────────────────────────────────────────
problems = []
rmse, mae, nr, nm, mse = {}, {}, {}, {}, {}  # (m, tag, seed) -> value; rmse / mae as in the metrics files
for r in export_per_seed.itertuples():
    if r.method not in METHODS or int(r.seed) not in SEEDS:
        continue
    k = (r.method, r.target, int(r.seed))
    rmse[k], mae[k], nr[k], nm[k], mse[k] = r.RMSE_file, r.MAE_file, r.nRMSE, r.nMAE, r.MSE
for m in METHODS:
    for tag, _ in TARGETS:
        missing = [s for s in SEEDS if (m, tag, s) not in nr]
        if missing:
            problems.append(f"{m}/{tag}: seeds {missing} missing in the export")
        elif any(np.isnan(nr[(m, tag, s)]) for s in SEEDS):
            problems.append(f"{m}/{tag}: NaN")
P("validity: method/target/seed rows", len(nr), "problems:", problems or "none")
if problems:
    sys.exit("incomplete export, run the missing trainings / predict.py and then plots/export_summary.py")

# per-seed long csv
with open(os.path.join(SUMMARY, "nrmse_per_seed.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "target", "seed", "RMSE_file", "MAE_file", "sigma_train", "nRMSE", "nMAE", "MSE"])
    for m in METHODS:
        for tag, _ in TARGETS:
            for s in SEEDS:
                w.writerow([m, tag, s, rmse[(m, tag, s)], mae[(m, tag, s)], sigma[(tag, s)],
                            round(nr[(m, tag, s)], 6), round(nm[(m, tag, s)], 6), round(mse[(m, tag, s)], 6)])

stats = {}  # (m, tag) -> dict
for m in METHODS:
    for tag, _ in TARGETS:
        a = np.array([nr[(m, tag, s)] for s in SEEDS])
        b = np.array([nm[(m, tag, s)] for s in SEEDS])
        c = np.array([mse[(m, tag, s)] for s in SEEDS])
        stats[(m, tag)] = {
            "nrmse": a.mean(), "nrmse_std": a.std(ddof=1), "nmae": b.mean(), "nmae_std": b.std(ddof=1),
            "mse": c.mean(), "mse_std": c.std(ddof=1),
        }
with open(os.path.join(SUMMARY, "nrmse_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["target", "method", "nRMSE_mean", "nRMSE_std", "nMAE_mean", "nMAE_std", "MSE_mean", "MSE_std"])
    for tag, _ in TARGETS:
        for m in METHODS:
            r = stats[(m, tag)]
            w.writerow([tag, m] + [round(r[k], 5) for k in ("nrmse", "nrmse_std", "nmae", "nmae_std", "mse", "mse_std")])

# sanity: nRMSE < 1
bad = [(m, t, round(stats[(m, t)]["nrmse"], 3)) for m in METHODS for t, _ in TARGETS if stats[(m, t)]["nrmse"] >= 1]
P("nRMSE >= 1 (mean over seeds):", bad or "none")

# ── tables ──────────────────────────────────────────────────────────────────
ref = "FF-Base"
tags = [t for t, _ in TARGETS]


def best_marks(vals, prec=3):
    r = [round(v, prec) for v in vals]
    mn = min(r)
    return [x == mn for x in r]


def table_rows(key, key_std, prec=3):
    lines = []
    for tag, label in TARGETS:
        vals = [stats[(m, tag)][key] for m in METHODS]
        marks = best_marks(vals, prec)
        cells = []
        for m, mk in zip(METHODS, marks, strict=False):
            r = stats[(m, tag)]
            c = f"{r[key]:.{prec}f} $\\pm$ {r[key_std]:.{prec}f}"
            cells.append(f"\\textbf{{{c}}}" if mk else c)
        lines.append(f"        {label:<22}& " + " & ".join(cells) + " \\\\")
    return lines


def mean_row(key, prec=3):
    vals = [np.mean([stats[(m, t)][key] for t in tags]) for m in METHODS]
    marks = best_marks(vals, prec)
    return [f"\\textbf{{{v:.{prec}f}}}" if mk else f"{v:.{prec}f}" for v, mk in zip(vals, marks, strict=False)]


def rel(key_mse="mse"):
    """geometric mean over targets of MSE(method)/MSE(FF-Base)."""
    return {m: gmean([stats[(m, t)]["mse"] / stats[(ref, t)]["mse"] for t in tags]) for m in METHODS}


def rel_mae():
    return {m: gmean([stats[(m, t)]["nmae"] / stats[(ref, t)]["nmae"] for t in tags]) for m in METHODS}


relm, relmae = rel(), rel_mae()
P("\n%% TABLE nRMSE rows")
for row in table_rows("nrmse", "nrmse_std"):
    P(row)
mr = mean_row("nrmse")
P("        \\midrule")
P("        Mean                  & " + " & ".join(mr) + " \\\\")
rv = [relm[m] for m in METHODS]
mk = best_marks(rv, 2)
P("        Rel.\\ \\acrshort{mse}  & " + " & ".join(
    ("1.00" if m == ref else (f"\\textbf{{{v:.2f}}}" if k else f"{v:.2f}")) for m, v, k in zip(METHODS, rv, mk, strict=False)) + " \\\\")
P("\n%% TABLE nMAE rows")
for row in table_rows("nmae", "nmae_std"):
    P(row)
mr = mean_row("nmae")
P("        \\midrule")
P("        Mean                  & " + " & ".join(mr) + " \\\\")
rv = [relmae[m] for m in METHODS]
mk = best_marks(rv, 2)
P("        Rel.\\ MAE             & " + " & ".join(
    ("1.00" if m == ref else (f"\\textbf{{{v:.2f}}}" if k else f"{v:.2f}")) for m, v, k in zip(METHODS, rv, mk, strict=False)) + " \\\\")

P("\nMean nRMSE:", {m: round(float(np.mean([stats[(m, t)]["nrmse"] for t in tags])), 4) for m in METHODS})
P("Mean nMAE :", {m: round(float(np.mean([stats[(m, t)]["nmae"] for t in tags])), 4) for m in METHODS})
P("Rel. MSE :", {m: round(relm[m], 4) for m in METHODS})
P("Rel. MAE :", {m: round(relmae[m], 4) for m in METHODS})
P("RMSE/MAE ratio (mean over targets of nRMSE/nMAE per target):",
  {m: round(float(np.mean([stats[(m, t)]["nrmse"] / stats[(m, t)]["nmae"] for t in tags])), 3) for m in METHODS})
P("Mean nRMSE excluding UJI (12 targets):",
  {m: round(float(np.mean([stats[(m, t)]["nrmse"] for t in tags if not t.startswith("UJI")])), 4) for m in METHODS})

# per-target best
P("\nBest method per target (nRMSE):")
for tag, label in TARGETS:
    order = sorted(METHODS, key=lambda m: stats[(m, tag)]["nrmse"])
    P(f"  {label:<22}", " < ".join(f"{m} {stats[(m, tag)]['nrmse']:.3f}" for m in order))

# ── steps ───────────────────────────────────────────────────────────────────
def step(a, b):
    r = [stats[(b, t)]["mse"] / stats[(a, t)]["mse"] for t in tags]
    k = sum(x < 1 for x in r)
    return gmean(r), st.median(r), k, dict(zip(tags, r, strict=False))


STEPS = [
    ("FF", "FF-Base", "FF-RCT"), ("FF", "FF-RCT", "FF-RGL"), ("FF", "FF-Base", "FF-RGL"),
    ("Ref", "Adam-Base", "FF-Base"), ("Ref", "Adam-Base", "FF-RCT"), ("Ref", "Adam-Base", "FF-RGL"),
]
P("\nSTEPS (ratio MSE second/first):")
step_data = {}
with open(os.path.join(SUMMARY, "steps.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["first", "second", "geo_mean", "median", "n_second_better", "n_targets"])
    for _fam, a, b in STEPS:
        g, md, k, per = step(a, b)
        step_data[(a, b)] = (g, md, k, per)
        P(f"  {a:10s}->{b:10s} geo {g:.3f}  median {md:.3f}  better {k}/14")
        w.writerow([a, b, round(g, 4), round(md, 4), k, len(tags)])
P("\nPer-target MSE ratio FF-RGL/FF-Base:", {t: round(step_data[("FF-Base", "FF-RGL")][3][t], 3) for t in tags})
P("Per-target MSE ratio FF-RCT/FF-Base:", {t: round(step_data[("FF-Base", "FF-RCT")][3][t], 3) for t in tags})
P("Per-target MSE ratio FF-RGL/FF-RCT:", {t: round(step_data[("FF-RCT", "FF-RGL")][3][t], 3) for t in tags})
P("Per-target MSE ratio FF-RGL/Adam-Base:", {t: round(step_data[("Adam-Base", "FF-RGL")][3][t], 3) for t in tags})
P("Per-target MSE ratio FF-Base/Adam-Base:", {t: round(1 / step_data[("Adam-Base", "FF-Base")][3][t], 3) for t in tags})
g, md, k, per = step_data[("Adam-Base", "FF-RGL")]
P("targets where FF-RGL beats Adam-Base:", [t for t in tags if per[t] < 1])
P("targets where FF-RCT beats Adam-Base:", [t for t in tags if step_data[("Adam-Base", "FF-RCT")][3][t] < 1])
P("targets where FF-Base beats Adam-Base:", [t for t in tags if step_data[("Adam-Base", "FF-Base")][3][t] < 1])
# MAE ladder
def step_mae(a, b):
    r = [stats[(b, t)]["nmae"] / stats[(a, t)]["nmae"] for t in tags]
    return gmean(r), sum(x < 1 for x in r)
P("MAE steps (geo, #better):", {f"{a}->{b}": tuple(round(x, 3) for x in step_mae(a, b)) for _, a, b in STEPS})
P("targets where FF-RGL has lower nMAE than Adam-Base:", [t for t in tags if stats[("FF-RGL", t)]["nmae"] < stats[("Adam-Base", t)]["nmae"]])
# gap closure
rA, rB, rR = relm["Adam-Base"], relm["FF-Base"], relm["FF-RGL"]
P("share of the log-gap FF-Base->Adam-Base closed by FF-RGL:", round(1 - math.log(rR / rA) / math.log(rB / rA), 3))
rC = relm["FF-RCT"]
P("share closed by FF-RCT:", round(1 - math.log(rC / rA) / math.log(rB / rA), 3))
# ordering criterion A: counts per target
P("criterion A, per target ordering RGL<RCT<Base:", [t for t in tags if stats[("FF-RGL", t)]["mse"] < stats[("FF-RCT", t)]["mse"] < stats[("FF-Base", t)]["mse"]])
P("RGL<RCT on:", sum(stats[("FF-RGL", t)]["mse"] < stats[("FF-RCT", t)]["mse"] for t in tags),
  " RCT<Base on:", sum(stats[("FF-RCT", t)]["mse"] < stats[("FF-Base", t)]["mse"] for t in tags))

# ── interpretation margin ───────────────────────────────────────────────────
P("\nMARGIN: median over targets of 2*std(nRMSE)/nRMSE per method:")
for m in METHODS:
    v = [2 * stats[(m, t)]["nrmse_std"] / stats[(m, t)]["nrmse"] for t in tags]
    P(f"  {m:10s} median {st.median(v):.3f}  mean {np.mean(v):.3f}  max {max(v):.3f}")
P("MSE rel std (std/mean of per-seed MSE) median:",
  {m: round(st.median([stats[(m, t)]["mse_std"] / stats[(m, t)]["mse"] for t in tags]), 3) for m in METHODS})

# ── groups ──────────────────────────────────────────────────────────────────
P("\nbest nRMSE per target / worst of the four:")
for tag, label in TARGETS:
    v = [stats[(m, tag)]["nrmse"] for m in METHODS]
    P(f"  {label:<22} best {min(v):.3f} worst {max(v):.3f}")

# ── UJI ─────────────────────────────────────────────────────────────────────
P("\nUJI (file scale [0,1], mean over seeds): RMSE / MAE")
for tag in ("UJIIndoorLoc_Longitude", "UJIIndoorLoc_Latitude"):
    P(" ", tag, {m: (round(float(np.mean([rmse[(m, tag, s)] for s in SEEDS])), 4),
                      round(float(np.mean([mae[(m, tag, s)] for s in SEEDS])), 4)) for m in METHODS},
      "nRMSE:", {m: round(stats[(m, tag)]["nrmse"], 3) for m in METHODS},
      "nMAE:", {m: round(stats[(m, tag)]["nmae"], 3) for m in METHODS})
    P("   per-seed RMSE (RGL):", [round(rmse[("FF-RGL", tag, s)], 4) for s in SEEDS],
      "(Adam):", [round(rmse[("Adam-Base", tag, s)], 4) for s in SEEDS],
      "(FF-Base):", [round(rmse[("FF-Base", tag, s)], 4) for s in SEEDS])
P("  sigma/range:", {t: round(sigma[(t, SEEDS[0])] / uji_range[t], 4) for t in uji_range},
  "sigma m:", {t: round(sigma[(t, SEEDS[0])], 2) for t in uji_range}, "range m:", {t: round(uji_range[t], 2) for t in uji_range})

# ── FFR section ─────────────────────────────────────────────────────────────
P("\nFFR SECTION")
for tag in ("Appliances_Energy_Appliances", "Machine_Tool_Wear_Vb"):
    sg = float(np.mean([sigma[(tag, s)] for s in SEEDS]))
    P(f"  {tag}: sigma mean over seeds {sg:.3f} (per seed {[round(sigma[(tag, s)], 3) for s in SEEDS]})")
    for m in METHODS:
        P(f"     {m:10s} RMSE mean {np.mean([rmse[(m, tag, s)] for s in SEEDS]):.3f} (std {np.std([rmse[(m, tag, s)] for s in SEEDS], ddof=1):.3f})"
          f" MAE mean {np.mean([mae[(m, tag, s)] for s in SEEDS]):.3f}  nRMSE {stats[(m, tag)]['nrmse']:.3f} nMAE {stats[(m, tag)]['nmae']:.3f}")
# training mean predictor on Appliances: nRMSE = sqrt(mean(y_test_scaled^2))
tm = []
for s in SEEDS:
    suf = "" if s == 42 else f"_s{s}"
    d = np.load(os.path.join(RGL_DATA, f"Appliances_Energy_Appliances_ff{suf}.npz"))
    tm.append(float(np.sqrt(np.mean(d["y_test"] ** 2))))
P("  Appliances training-mean predictor nRMSE per seed:", [round(x, 3) for x in tm],
  " MSE spread (max/min)^2-1 =", round((max(tm) / min(tm)) ** 2 - 1, 3))
# FFR published values converted
pub = {"Appliances_Energy_Appliances": (76.8, 78.5), "Machine_Tool_Wear_Vb": (13.5, 12.3)}
for tag, (ffr, bpur) in pub.items():
    sg = float(np.mean([sigma[(tag, s)] for s in SEEDS]))
    rg = float(np.mean([rmse[("FF-RGL", tag, s)] for s in SEEDS]))
    ad = float(np.mean([rmse[("Adam-Base", tag, s)] for s in SEEDS]))
    P(f"  {tag}: FFR nRMSE {ffr/sg:.3f}  BP-UR {bpur/sg:.3f}  RGL RMSE {rg:.3f}  nRMSE {rg/sg:.3f} ratio MSE RGL/FFR {(rg/ffr)**2:.3f};"
      f" MSE RGL/Adam {step_data[('Adam-Base','FF-RGL')][3][tag]:.3f}; Adam/FFR {(ad/ffr)**2:.3f}; FFR/BP-UR {(ffr/bpur)**2:.3f}")
# UJI: combine coordinates
for m in ("FF-RGL", "Adam-Base", "FF-Base", "FF-RCT"):
    comb = float(np.sqrt(np.mean([[rmse[(m, t, s) ] ** 2 for t in uji_range] for s in SEEDS])))
    P(f"  UJI combined RMSE [0,1] {m}: {comb:.4f}; ratio MSE vs FFR 0.017: {(comb/0.017)**2:.2f}"
      f" (range {(comb/0.0175)**2:.2f}..{(comb/0.0165)**2:.2f})")
    P(f"     in metres: long {np.mean([rmse[(m, 'UJIIndoorLoc_Longitude', s)] for s in SEEDS])*uji_range['UJIIndoorLoc_Longitude']:.2f}"
      f" lat {np.mean([rmse[(m, 'UJIIndoorLoc_Latitude', s)] for s in SEEDS])*uji_range['UJIIndoorLoc_Latitude']:.2f}")
P("  MTW: FF-Base / RCT / RGL / Adam nRMSE:", [round(stats[(m, 'Machine_Tool_Wear_Vb')]['nrmse'], 3) for m in ("FF-Base", "FF-RCT", "FF-RGL", "Adam-Base")])
P("  Appliances nMAE in Wh (RGL):", round(stats[("FF-RGL", "Appliances_Energy_Appliances")]["nmae"] * float(np.mean([sigma[("Appliances_Energy_Appliances", s)] for s in SEEDS])), 2),
  " Adam:", round(float(np.mean([mae[("Adam-Base", "Appliances_Energy_Appliances", s)] for s in SEEDS])), 2))

# ── layer ratios & cross-check ──────────────────────────────────────────────
lr_seeds = pd.read_csv(os.path.join(ROOT, "plots", "layer1_error_ratio", "layer1_error_ratio.csv"))  # one row per seed
P("\nLAYER RATIO cross-check (every seed): sqrt(mse_final) vs nRMSE of that seed")
bad_x = []
for _, r in lr_seeds.iterrows():
    if r["method"] not in METHODS:
        continue
    k = (r["method"], r["dataset"], int(r["seed"]))
    if k not in nr:
        continue
    a, b = math.sqrt(r["mse_final"]), nr[k]
    if abs(a - b) / b > 0.02:
        bad_x.append((r["method"], r["dataset"], int(r["seed"]), round(a, 4), round(b, 4)))
P("  disagreements > 2 %:", bad_x or "none")
P("  layer-0 (mean predictor) MSE of cascades should be ~1 -> see summaries below (mean over seeds)")
for m, folder in (("FF-RCT", "layer_error_fo_rct"), ("FF-RGL", "layer_error_ff_residual_goodness_landscape")):
    df = pd.read_csv(os.path.join(ROOT, "plots", folder, "summary.csv"))
    if "split" in df.columns:
        d0 = df[(df.split == "test") & (df.layer == 0)].groupby("dataset", as_index=False).mean(numeric_only=True)
        P(f"  {m} layer-0 test MSE:", dict(zip(d0.dataset.str[:12], d0.mse.round(3), strict=False)))
    else:
        d0 = df[df.layer == "mean"]
        P(f"  {m} layer-0 (mean) rows:", dict(zip(d0.dataset.str[:12], d0.iloc[:, 3:].round(3).values.tolist()[:14], strict=False)))

P("\nLAYER RATIOS per target (MSE1/MSEL, mean over the seeds):")
lr = lr_seeds.groupby(["method", "dataset"], as_index=False)["error_ratio"].mean()
piv = lr.pivot(index="dataset", columns="method", values="error_ratio").reindex(tags)[["FF-Base", "FF-RCT", "FF-RGL", "Adam-Base"]]
P(piv.round(2).to_string())
for m in ["FF-Base", "FF-RCT", "FF-RGL", "Adam-Base"]:
    v = piv[m].dropna()
    P(f"  {m:10s} n={len(v)} median {v.median():.3f} share removed 1-1/med {1-1/v.median():.3f} geo {gmean(list(v)):.3f}"
      f" max {v.max():.2f} >1.5: {list(v[v>1.5].index)} <1: {list(v[v<1].index)}")
piv.round(4).to_csv(os.path.join(SUMMARY, "layer_ratio_pivot.csv"))

# ── effective rank ──────────────────────────────────────────────────────────
def load_rank():
    """All spectra, one row per (method, state, dataset, layer): the mean over the seeds of each summary."""
    f1 = pd.read_csv(os.path.join(ROOT, "plots", "spectrum_fo_basic", "summary.csv"))
    f2 = pd.read_csv(os.path.join(ROOT, "plots", "spectrum_fo_rct", "summary.csv"))
    f3 = pd.read_csv(os.path.join(ROOT, "plots", "ff_residual_goodness_landscape", "fig_rgl_spectrum_summary.csv"))
    f3["method"], f3["state"] = "ff_rgl", "trained"
    mp = {("adam"): "Adam-Base", ("forward_once"): "FF-Base", ("fo_rct"): "FF-RCT", ("ff_rgl"): "FF-RGL"}
    keys = ["method", "dataset", "state", "layer"]
    parts = []
    for df in (f1, f2, f3):
        num = [c for c in df.select_dtypes("number").columns if c not in keys + ["seed"]]
        parts.append(df.groupby(keys, as_index=False)[num].mean())
    allr = pd.concat(parts, ignore_index=True)
    allr["label"] = allr["method"].map(mp)
    return allr


rk = load_rank()
tr = rk[rk.state == "trained"]
P("\nEFFECTIVE RANK (trained), median over 14 datasets and per-layer; ratio L3/L1 of medians and median of per-dataset ratios")
rk_rows = []
for m in ["Adam-Base", "FF-Base", "FF-RCT", "FF-RGL"]:
    t = tr[tr.label == m].pivot(index="dataset", columns="layer", values="effective_rank")
    med = t.median()
    P(f"  {m:10s} n={len(t)} medians L1/L2/L3 = {med[1]:.2f}/{med[2]:.2f}/{med[3]:.2f}  L3/L1 {med[3]/med[1]:.2f}  median per-dataset L3/L1 {(t[3]/t[1]).median():.2f}"
      f"  L3<L1 on {(t[3]<t[1]).sum()}/14  share of width L1 {med[1]/64*100:.1f} % L2 {med[2]/32*100:.1f} % L3 {med[3]/16*100:.1f} %")
    rk_rows.append([m, "trained", med[1], med[2], med[3]])
    if m != "FF-RGL":
        u = rk[(rk.state == "init") & (rk.label == m)].pivot(index="dataset", columns="layer", values="effective_rank")
        mu = u.median()
        P(f"       untrained medians {mu[1]:.2f}/{mu[2]:.2f}/{mu[3]:.2f}")
        rk_rows.append([m, "untrained", mu[1], mu[2], mu[3]])
pd.DataFrame(rk_rows, columns=["method", "state", "L1", "L2", "L3"]).round(3).to_csv(os.path.join(SUMMARY, "effective_rank_trained_untrained.csv"), index=False)
# datasets-level rank table
rk_t = tr.pivot_table(index=["label", "dataset"], columns="layer", values="effective_rank")
rk_t.round(3).to_csv(os.path.join(SUMMARY, "effective_rank_per_dataset.csv"))
# Concrete
for m in ["FF-Base", "FF-RCT", "FF-RGL", "Adam-Base"]:
    c = tr[(tr.label == m) & (tr.dataset == "Concrete_Compressive_Strength")]
    P(f"  Concrete {m}: ranks", c.sort_values("layer").effective_rank.tolist(), "dims99", c.sort_values("layer").dims_99.tolist(),
      "top1", c.sort_values("layer").top1_share.round(3).tolist())
# top-1 share medians
for m in ["Adam-Base", "FF-Base", "FF-RCT", "FF-RGL"]:
    t = tr[tr.label == m].pivot(index="dataset", columns="layer", values="top1_share")
    P(f"  {m:10s} median top1_share L1/L2/L3 {t.median()[1]:.2f}/{t.median()[2]:.2f}/{t.median()[3]:.2f}")

# ── cost ────────────────────────────────────────────────────────────────────
# from the unified export (same numbers as plots/comparisons/comparison_{flops,memory}.csv: total_flops of the
# performance file, i.e. ``total_GFLOPs``; the rest is converted back to FLOPs / bytes so that the code below is unchanged)
cols = {"Adam-Base": "fo_basic_adam", "FF-Base": "fo_basic_forward_once", "FF-RCT": "fo_rct_forward_once", "FF-RGL": "ff_residual_goodness_landscape_forward"}
_tags = [t for t, _ in TARGETS]


def _wide(field, scale, name):
    p = export_summary[export_summary.method.isin(METHODS)].pivot(index="target", columns="method", values=field)
    p = p.reindex(_tags)
    return pd.DataFrame({f"{cols[m]}_{name}": p[m].astype(float) * scale for m in METHODS}).reset_index(names="tag")


fl = _wide("total_GFLOPs", 1e9, "total_flops").merge(
    _wide("inference_kFLOPs_per_sample", 1e3, "inference_flops_per_sample"), on="tag")
me = _wide("state_KiB", 1024, "model_state_bytes").merge(
    _wide("peak_heap_MiB", 2**20, "peak_train_step_bytes"), on="tag")
ch = "California_Housing_MedHouseVal"
P("\nCOST California Housing:")
for m in METHODS:
    c = cols[m]
    a = fl[fl.tag == ch]
    b = me[me.tag == ch]
    P(f"  {m:10s} train GFLOPs {a[c + '_total_flops'].iloc[0]/1e9:8.2f}  inference kFLOPs {a[c + '_inference_flops_per_sample'].iloc[0]/1e3:8.2f}"
      f"  state KiB {b[c + '_model_state_bytes'].iloc[0]/1024:8.1f}  peak MiB {b[c + '_peak_train_step_bytes'].iloc[0]/2**20:8.2f}")
P("  median over targets of ratio to FF-Base: train / inference / state / peak")
for m in METHODS:
    c, cb = cols[m], cols["FF-Base"]
    rt = (fl[c + "_total_flops"] / fl[cb + "_total_flops"])
    ri = (fl[c + "_inference_flops_per_sample"] / fl[cb + "_inference_flops_per_sample"])
    rs = (me[c + "_model_state_bytes"] / me[cb + "_model_state_bytes"])
    rp = (me[c + "_peak_train_step_bytes"] / me[cb + "_peak_train_step_bytes"])
    P(f"  {m:10s} train {rt.median():.2f} (min {rt.min():.2f} max {rt.max():.2f})  inf {ri.median():.2f} (min {ri.min():.2f} max {ri.max():.2f}) at {fl.tag[ri.idxmin()]}"
      f"  state {rs.median():.2f}  peak {rp.median():.2f}")
c, ca = cols["FF-RGL"], cols["Adam-Base"]
rr = fl[c + "_total_flops"] / fl[ca + "_total_flops"]
P(f"  RGL/Adam train ratio median {rr.median():.2f} (min {rr.min():.2f} max {rr.max():.2f})")
for m in ("FF-Base", "FF-RCT"):
    r_ = fl[cols[m] + "_total_flops"] / fl[ca + "_total_flops"]
    P(f"  {m}/Adam train ratio median {r_.median():.3f} Adam/{m}: {1/r_.median():.2f}")
P("  inference kFLOPs range other methods (all targets):",
  {m: (round(fl[cols[m] + "_inference_flops_per_sample"].min() / 1e3, 2), round(fl[cols[m] + "_inference_flops_per_sample"].max() / 1e3, 2)) for m in METHODS})
P("  peak MiB over all targets:", {m: (round(me[cols[m] + "_peak_train_step_bytes"].min() / 2**20, 3), round(me[cols[m] + "_peak_train_step_bytes"].max() / 2**20, 3)) for m in METHODS})
for m in ("FF-Base", "FF-RCT"):
    pk = me[cols[m] + "_peak_train_step_bytes"] / 2**20
    P(f"  {m} peak max at {me.tag[pk.idxmax()]} {pk.max():.2f} MiB; Cal.Housing {pk[me.tag == ch].iloc[0]:.2f}")
pk = me[cols["Adam-Base"] + "_peak_train_step_bytes"] / 2**20
P(f"  Adam peak Cal.Housing {pk[me.tag == ch].iloc[0]:.3f}; range {pk.min():.3f}..{pk.max():.3f}")
P("  state KiB range RGL:", round(me[cols['FF-RGL'] + '_model_state_bytes'].min() / 1024, 1), round(me[cols['FF-RGL'] + '_model_state_bytes'].max() / 1024, 1))

with open(os.path.join(SUMMARY, "aggregates.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "mean_nRMSE", "mean_nMAE", "rel_MSE_vs_FF-Base", "rel_MAE_vs_FF-Base"])
    for m in METHODS:
        w.writerow([m, round(float(np.mean([stats[(m, t)]["nrmse"] for t in tags])), 4),
                    round(float(np.mean([stats[(m, t)]["nmae"] for t in tags])), 4), round(relm[m], 4), round(relmae[m], 4)])

with open(os.path.join(OUT, "..", "..", "..", "..", "..", "forward-forward-research", "plots", "thesis_report.txt")
          if False else os.path.join(SUMMARY, "report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
