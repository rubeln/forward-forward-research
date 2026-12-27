"""Appendix B tables (effective rank trained/init for four methods; RGL before/after layer normalization) and the
effective-rank summaries incl. the untrained RGL. Reads existing summary CSVs only.

Usage: ~/ff-venv/bin/python plots/thesis_appendix.py <OUT_DIR=thesis img/comparisons>
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
SUMMARY = os.path.join(OUT, "summary")
PL = os.path.join(ROOT, "plots")
TARGETS = [
    ("California_Housing_MedHouseVal", "California Housing"), ("Diabetes_Progress", "Diabetes"),
    ("Energy_Efficiency_Heating_Load", "Energy Efficiency (heating)"), ("Energy_Efficiency_Cooling_Load", "Energy Efficiency (cooling)"),
    ("Superconductivity_Critical_Temp", "Superconductivity"), ("Concrete_Compressive_Strength", "Concrete"),
    ("Airfoil_Sound_Pressure", "Airfoil"), ("Wine_Quality_Quality", "Wine Quality"), ("Bike_Sharing_Count", "Bike Sharing"),
    ("Auto_MPG_MPG", "Auto MPG"), ("Appliances_Energy_Appliances", "Appliances Energy"), ("Machine_Tool_Wear_Vb", "Machine Tool Wear"),
    ("UJIIndoorLoc_Longitude", "UJIIndoorLoc (longitude)"), ("UJIIndoorLoc_Latitude", "UJIIndoorLoc (latitude)"),
]
rep = []


def P(*a):
    s = " ".join(str(x) for x in a)
    rep.append(s)
    print(s)


def seed_mean(df, keys):
    """One row per key: the numeric columns averaged over the seeds of the summary (``seed`` column; a file without
    one is a single seed).  The pivots below need unique (dataset, layer, ...) keys."""
    if "seed" not in df.columns:
        return df
    num = [c for c in df.select_dtypes("number").columns if c not in keys + ["seed"]]
    return df.groupby(keys, as_index=False)[num].mean()


f1 = seed_mean(pd.read_csv(os.path.join(PL, "spectrum_fo_basic", "summary.csv")), ["method", "dataset", "state", "layer"])
f2 = seed_mean(pd.read_csv(os.path.join(PL, "spectrum_fo_rct", "summary.csv")), ["method", "dataset", "state", "layer"])
f3 = seed_mean(pd.read_csv(os.path.join(PL, "ff_residual_goodness_landscape", "fig_rgl_spectrum_summary.csv")), ["dataset", "layer"])
f4 = seed_mean(pd.read_csv(os.path.join(PL, "ff_residual_goodness_landscape", "fig_rgl_spectrum_init_summary.csv")), ["dataset", "layer"])

R = {}  # (label, state) -> DataFrame index dataset, columns 1..3
for label, df, key in (("Adam-Base", f1, "adam"), ("FF-Base", f1, "forward_once"), ("FF-RCT", f2, "fo_rct")):
    d = df[df.method == key]
    for state, name in (("trained", "trained"), ("init", "init")):
        R[(label, name)] = d[d.state == state].pivot(index="dataset", columns="layer", values="effective_rank")
R[("FF-RGL", "trained")] = f4.pivot(index="dataset", columns="layer", values="erank_ln_trained")
R[("FF-RGL", "init")] = f4.pivot(index="dataset", columns="layer", values="erank_ln_init")
# consistency check with the previous RGL summary
chk = f3.pivot(index="dataset", columns="layer", values="effective_rank")
P("max |trained LN rank (init script) - fig_rgl_spectrum_summary| =", float(np.abs(chk - R[("FF-RGL", "trained")].loc[chk.index]).max().max()))

METHODS = ["Adam-Base", "FF-Base", "FF-RCT", "FF-RGL"]
tags = [t for t, _ in TARGETS]
ratio = {m: (R[(m, "trained")].loc[tags] / R[(m, "init")].loc[tags]) for m in METHODS}

P("\n%% Table tab:spectrum-collapse rows (ratio trained/init)")
for tag, label in TARGETS:
    cells = []
    for m in METHODS:
        cells += [f"{ratio[m].loc[tag, L]:.2f}" for L in (1, 2, 3)]
    P(f"        {label:<28}& " + " & ".join(cells) + " \\\\")
cells = []
for m in METHODS:
    cells += [f"{ratio[m][L].median():.2f}" for L in (1, 2, 3)]
P("        \\midrule")
P(f"        {'Median':<28}& " + " & ".join(cells) + " \\\\")
P("\ncounts below 1 and medians per method/layer:")
for m in METHODS:
    P(" ", m, {L: (int((ratio[m][L] < 1).sum()), round(float(ratio[m][L].median()), 2), round(float(ratio[m][L].min()), 2), round(float(ratio[m][L].max()), 2)) for L in (1, 2, 3)})
    mx = ratio[m].stack().idxmin()
    P("    lowest ratio:", mx, round(float(ratio[m].stack().min()), 2), " highest:", ratio[m].stack().idxmax(), round(float(ratio[m].stack().max()), 2))

# medians of ranks trained/untrained
rows = []
for m in METHODS:
    for state in ("trained", "init"):
        md = R[(m, state)].loc[tags].median()
        rows.append([m, "trained" if state == "trained" else "untrained", md[1], md[2], md[3]])
        P(f"  median rank {m:10s} {state:8s} {md[1]:.2f}/{md[2]:.2f}/{md[3]:.2f}")
pd.DataFrame(rows, columns=["method", "state", "L1", "L2", "L3"]).round(3).to_csv(os.path.join(SUMMARY, "effective_rank_trained_untrained.csv"), index=False)
P("  RGL: L3<L1 trained on", int((R[("FF-RGL", "trained")][3] < R[("FF-RGL", "trained")][1]).sum()), "datasets")

# Table spectrum-norm: RGL relu vs LN trained, also init
P("\n%% Table tab:spectrum-norm rows: relu L1, LN L1, relu L2, LN L2, relu L3, LN L3 (trained)")
rl = f4.pivot(index="dataset", columns="layer", values="erank_relu_trained").loc[tags]
ln = f4.pivot(index="dataset", columns="layer", values="erank_ln_trained").loc[tags]
rli = f4.pivot(index="dataset", columns="layer", values="erank_relu_init").loc[tags]
lni = f4.pivot(index="dataset", columns="layer", values="erank_ln_init").loc[tags]
for tag, label in TARGETS:
    cells = []
    for L in (1, 2, 3):
        cells += [f"{rl.loc[tag, L]:.1f}", f"{ln.loc[tag, L]:.1f}"]
    P(f"        {label:<28}& " + " & ".join(cells) + " \\\\")
cells = []
for L in (1, 2, 3):
    cells += [f"{rl[L].median():.1f}", f"{ln[L].median():.1f}"]
P("        \\midrule")
P(f"        {'Median':<28}& " + " & ".join(cells) + " \\\\")
d = ln - rl
P("LN - ReLU: raises on (k of 14) per layer:", {L: int((d[L] > 0).sum()) for L in (1, 2, 3)},
  "median change:", {L: round(float(d[L].median()), 2) for L in (1, 2, 3)}, "max:", round(float(d.stack().max()), 2), d.stack().idxmax())
P("lowers on:", {L: int((d[L] < 0).sum()) for L in (1, 2, 3)}, "min change", round(float(d.stack().min()), 2), d.stack().idxmin())
P("median ratio trained/init after LN:", {L: round(float((ln[L] / lni[L]).median()), 2) for L in (1, 2, 3)},
  " before (ReLU):", {L: round(float((rl[L] / rli[L]).median()), 2) for L in (1, 2, 3)})
P("ratio<1 in L1 after LN on", int(((ln[1] / lni[1]) < 1).sum()), "of 14; before", int(((rl[1] / rli[1]) < 1).sum()))
P("median erank LN trained / init:", {L: (round(float(ln[L].median()), 2), round(float(lni[L].median()), 2)) for L in (1, 2, 3)})

# copy the init summary to the thesis
f4.to_csv(os.path.join(OUT, "..", "spectrum", "spectrum_summary_rgl_init_ln_relu.csv"), index=False)
with open(os.path.join(SUMMARY, "report_appendix.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
