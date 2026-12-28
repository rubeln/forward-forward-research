#!/usr/bin/env python3
"""
export_summary.py - one unified, budget-aware results file for every method and control (no training)
=====================================================================================================
Reads the per-seed metrics CSVs (``<Dataset>_<Target>_metrics_<mode>.csv``: one row per seed + ``mean`` + ``std``) and the
``performance/performance_summary.csv`` of every method and control, converts the errors to the standardised scale and
writes ONE long-lived source of truth that every table / figure script should read instead of re-deriving numbers:

    <OUT>/per_seed.csv      long format, one row per method / target / seed:  nRMSE, nMAE, MSE (+ the raw file values)
    <OUT>/summary.csv       one row per method / target:
                              per-seed  nRMSE_s42 ... , nMAE_s42 ... , MSE_s42 ...
                              aggregates  <metric>_mean / _median / _iqr / _std / _min / _max   (metric = nRMSE, nMAE, MSE)
                              budget      train_GFLOPs, total_GFLOPs, inference_kFLOPs_per_sample, update_count,
                                          peak_heap_MiB, peak_inference_heap_MiB, state_KiB, [wall_clock_seconds]
    <OUT>/summary.json      the same records, nested (per_seed / aggregate / budget) + the definitions of every column
    sigma_train.csv         sigma_train of every target / seed used for the conversion

Definitions (identical to ``plots/thesis_numbers.py``)
    sigma_train   std of the training portion of that seed's split (the ``y_std`` of the RGL ``data/*.npz``); UJIIndoorLoc:
                  population std of ``trainingData.csv`` and, because its file errors are divided by the training RANGE,
                  nRMSE = RMSE_01 * range / sigma_train.
    nRMSE, nMAE   RMSE / sigma_train, MAE / sigma_train.         MSE = nRMSE^2 (standardised-target MSE).
    median, IQR   numpy percentile (linear interpolation): IQR = P75 - P25 over the seeds.   std = sample std (ddof=1).
    train_GFLOPs  FLOPs of the training updates (+ the per-epoch range refresh of RGL), diagnostic evaluation excluded.
    total_GFLOPs  the ``total_flops`` column of the performance file (training + the evaluation done during the run);
                  this is the number the earlier thesis tables used.
    inference_kFLOPs_per_sample   FLOPs of one single-sample prediction.
    update_count  number of optimiser steps of the whole run: one per sample for the online methods, one per mini-batch
                  for B=32 methods; for RGL one *simultaneous* step updates all layers (``update_steps``, or the
                  layer updates ``n_updates`` divided by the active depth for runs recorded before that column existed).
    peak_heap_MiB peak additional heap of one training step (tracemalloc);  state_KiB: parameters + optimiser state + buffers.
    wall_clock_seconds   only with --wall-clock: ``wall_time_s`` of the base-seed run.  It includes the FLOP / memory
                  probes and is only comparable when the runs shared hardware and thread settings (OMP/OPENBLAS = 1).
FLOPs / memory are only recorded for the base seed (they do not depend on the seed).

A method / target is exported with the seeds listed in ``meta.seeds`` of summary.json.  By default (``--seeds auto``)
these are the seeds that EVERY exported method / target pair was trained with (intersection over all metrics files), so
the tables and figures compare the same seeds; seeds that some method lacks are reported and left out.  Explicit lists
(``--seeds 42,43``) are checked the same way: a missing seed makes that method / target be skipped and reported.

Usage:
    python3 plots/export_summary.py
    python3 plots/export_summary.py --out plots/summary --wall-clock
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RGL = "ff_residual_goodness_landscape"

# label -> (project dir, results dir, mode = metrics-file suffix = ``mode`` column of the performance file)
METHODS = {
    "Adam-Base": ("fo_basic", "results_comparison_adam", "adam"),
    "Adam-Base-MB32": ("fo_basic", "results_comparison_adam_mb32", "adam_mb32"),
    "FF-Base": ("fo_basic", "results_comparison_forward", "forward_once"),
    "FF-RCT": ("fo_rct", "results", "forward_once"),
    "FF-RGL": (RGL, "results", "forward_forward"),
    "FF-RGL-Val": (RGL, "results", "forward_forward_val"),
    "FF-RGL-NoResidual": (RGL, "results", "forward_forward_noresidual"),
    "FF-RGL-NoSkip": (RGL, "results", "forward_forward_noskip"),
    "FF-RGL-NoResidual-NoSkip": (RGL, "results", "forward_forward_noresidual_noskip"),
}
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
KNOWN_DATASETS = (
    "California_Housing",
    "Diabetes",
    "Energy_Efficiency",
    "Superconductivity",
    "Concrete",
    "Airfoil",
    "Wine_Quality",
    "Bike_Sharing",
    "Auto_MPG",
    "Appliances_Energy",
    "Machine_Tool_Wear",
    "UJIIndoorLoc",
)
METRICS = ("nRMSE", "nMAE", "MSE")
STATS = ("mean", "median", "iqr", "std", "min", "max")


def split_tag(tag: str) -> tuple:
    for d in KNOWN_DATASETS:
        if tag.startswith(d + "_"):
            return d, tag[len(d) + 1 :]
    return tag, ""


def suffix(seed: int) -> str:
    return "" if seed == 42 else f"_s{seed}"


# ── sigma_train ─────────────────────────────────────────────────────────────


def sigma_train(seeds: list) -> tuple:
    """({(tag, seed): sigma}, {tag: UJI range}) - see the module docstring."""
    sigma, uji_range = {}, {}
    uji = pd.read_csv(ROOT / "datasets" / "UJIIndoorLoc" / "trainingData.csv")
    for tag, col in (("UJIIndoorLoc_Longitude", "LONGITUDE"), ("UJIIndoorLoc_Latitude", "LATITUDE")):
        v = uji[col].values.astype(float)
        uji_range[tag] = float(v.max() - v.min())
        for s in seeds:
            sigma[(tag, s)] = float(v.std())
    for tag, _ in TARGETS:
        if tag.startswith("UJI"):
            continue
        for s in seeds:
            with np.load(ROOT / RGL / "data" / f"{tag}_ff{suffix(s)}.npz") as d:
                sigma[(tag, s)] = float(d["y_std"])
    return sigma, uji_range


# ── metrics ─────────────────────────────────────────────────────────────────


def available_seeds(method: str, tag: str):
    """Sorted seeds of a method / target that have finite MAE and RMSE in its metrics file, or None if no file."""
    project, results_dir, mode = METHODS[method]
    path = ROOT / project / results_dir / f"{tag}_metrics_{mode}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    df = df[~df.index.astype(str).isin(["mean", "std"])]
    df = df[np.isfinite(df[["MAE", "RMSE"]].astype(float)).all(axis=1)]
    return sorted(int(i) for i in df.index)


def read_metrics(method: str, tag: str, seeds: list):
    """DataFrame (index = the requested seeds) with MAE / RMSE of one method / target, or (None, reason).
    The file may hold more seeds than requested; only the requested ones are read."""
    project, results_dir, mode = METHODS[method]
    path = ROOT / project / results_dir / f"{tag}_metrics_{mode}.csv"
    if not path.exists():
        return None, "missing file"
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    missing = [s for s in seeds if str(s) not in df.index]
    if missing:
        return None, f"seeds {missing} not in the file"
    out = df.loc[[str(s) for s in seeds], ["MAE", "RMSE"]].astype(float)
    if out.isna().any().any():
        return None, "NaN"
    out.index = seeds
    return out, ""


def aggregate(values: np.ndarray) -> dict:
    q25, q75 = np.percentile(values, [25, 75])
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "iqr": float(q75 - q25),
        "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        "min": float(values.min()),
        "max": float(values.max()),
    }


# ── budget ──────────────────────────────────────────────────────────────────


def read_performance(project: str) -> dict:
    path = ROOT / project / "performance" / "performance_summary.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {(r["dataset"], r["output"], r["mode"]): r for r in csv.DictReader(f)}


def num(row: dict, *cols):
    """First non-empty numeric value among ``cols`` (None if there is none)."""
    for c in cols:
        v = row.get(c, "")
        if v not in ("", None):
            return float(v)
    return None


def budget(method: str, tag: str, perf: dict, wall_clock: bool) -> dict:
    project, _, mode = METHODS[method]
    dataset, output = split_tag(tag)
    row = perf.get((dataset, output, mode))
    if row is None:
        return {}
    train = (num(row, "flops_train") or 0.0) + (num(row, "flops_refresh") or 0.0)
    steps = num(row, "update_steps")
    if steps is None:  # recorded before ``update_steps`` existed
        n_upd = num(row, "n_updates")
        steps = n_upd / num(row, "active_depth") if project == RGL and n_upd else n_upd
    peak = num(row, "peak_train_step_bytes", "peak_train_bytes")
    peak_inf = num(row, "peak_inference_bytes")
    out = {
        "train_GFLOPs": train / 1e9,
        "total_GFLOPs": num(row, "total_flops") / 1e9,
        "inference_kFLOPs_per_sample": num(row, "inference_flops_per_sample") / 1e3,
        "update_count": steps,
        "peak_heap_MiB": peak / 2**20 if peak is not None else None,
        "peak_inference_heap_MiB": peak_inf / 2**20 if peak_inf is not None else None,
        "state_KiB": num(row, "model_state_bytes") / 1024,
    }
    if wall_clock:
        out["wall_clock_seconds"] = num(row, "wall_time_s")
    return out


# ── main ────────────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--seeds",
        default="auto",
        help="'auto' (default): every seed that all exported method/target pairs were trained with; "
        "or a comma-separated list, e.g. 42,43,44",
    )
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "summary")
    ap.add_argument("--methods", default=None, help="comma-separated subset of: " + ", ".join(METHODS))
    ap.add_argument("--wall-clock", action="store_true", help="also export wall_clock_seconds (see docstring)")
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(",")] if args.methods else list(METHODS)
    unknown = set(methods) - set(METHODS)
    if unknown:
        ap.error(f"unknown method(s) {sorted(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)

    # seeds available per method / target (from the metrics files)
    avail = {}
    for m in methods:
        for tag, _ in TARGETS:
            s = available_seeds(m, tag)
            if s is not None:
                avail[(m, tag)] = s
    if not avail:
        sys.exit("no metrics file found for the selected methods")
    if args.seeds == "auto":
        seeds = sorted(set.intersection(*(set(v) for v in avail.values())))
        union = sorted(set.union(*(set(v) for v in avail.values())))
        if not seeds:
            sys.exit("the methods share no common seed; see the metrics files")
        dropped = [s for s in union if s not in seeds]
        print(f"seeds used (trained by every method/target): {seeds}")
        if dropped:
            print(f"  seeds NOT used (not trained by every method/target): {dropped}")
            per_method = {}
            for (m, _tag), v in avail.items():
                per_method.setdefault(m, set()).update(v)
            for m, v in per_method.items():
                print(f"    {m:20s} trained with {sorted(v)}")
        # sigma_train of a seed is read from its RGL data file: a seed without one cannot be converted
        no_data = [
            s
            for s in seeds
            if not all(
                (ROOT / RGL / "data" / f"{tag}_ff{suffix(s)}.npz").exists()
                for tag, _ in TARGETS
                if not tag.startswith("UJI")
            )
        ]
        if no_data:
            seeds = [s for s in seeds if s not in no_data]
            print(f"  seeds NOT used (no RGL data file data/<tag>_ff[_s<seed>].npz, run generate_data.py --seeds N): {no_data}")
            if not seeds:
                sys.exit("no seed with both metrics for every method/target and an RGL data file")
            print(f"seeds used: {seeds}")
    else:
        seeds = [int(s) for s in args.seeds.split(",")]

    try:
        sigma, uji_range = sigma_train(seeds)
    except FileNotFoundError as e:
        sys.exit(f"missing data file for a requested seed ({e}); generate it with generate_data.py --seeds N")
    with open(args.out / "sigma_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "seed", "sigma_train_original_unit", "range_original_unit"])
        for tag, _ in TARGETS:
            for s in seeds:
                w.writerow([tag, s, round(sigma[(tag, s)], 6), round(uji_range.get(tag, float("nan")), 6)])

    perf_cache = {p: read_performance(p) for p in {METHODS[m][0] for m in methods}}
    labels = dict(TARGETS)
    per_seed_rows, records, skipped = [], [], []

    for order, method in enumerate(methods):
        for t_order, (tag, _) in enumerate(TARGETS):
            df, why = read_metrics(method, tag, seeds)
            if df is None:
                skipped.append((method, tag, why))
                continue
            scale = {s: (uji_range[tag] if tag.startswith("UJI") else 1.0) / sigma[(tag, s)] for s in seeds}
            per_seed = {}
            for s in seeds:
                nrmse = float(df.loc[s, "RMSE"]) * scale[s]
                nmae = float(df.loc[s, "MAE"]) * scale[s]
                per_seed[s] = {"nRMSE": nrmse, "nMAE": nmae, "MSE": nrmse**2}
                per_seed_rows.append(
                    [method, tag, s, float(df.loc[s, "RMSE"]), float(df.loc[s, "MAE"]), sigma[(tag, s)], nrmse, nmae, nrmse**2]
                )
            agg = {m: aggregate(np.array([per_seed[s][m] for s in seeds])) for m in METRICS}
            records.append(
                {
                    "method": method,
                    "method_order": order,
                    "target": tag,
                    "target_label": labels[tag],
                    "target_order": t_order,
                    "n_seeds": len(seeds),
                    "per_seed": {str(s): per_seed[s] for s in seeds},
                    "aggregate": agg,
                    "budget": budget(method, tag, perf_cache[METHODS[method][0]], args.wall_clock),
                }
            )

    # per_seed.csv
    with open(args.out / "per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "target", "seed", "RMSE_file", "MAE_file", "sigma_train", "nRMSE", "nMAE", "MSE"])
        w.writerows(per_seed_rows)

    # summary.csv (wide)
    budget_cols = [
        "train_GFLOPs",
        "total_GFLOPs",
        "inference_kFLOPs_per_sample",
        "update_count",
        "peak_heap_MiB",
        "peak_inference_heap_MiB",
        "state_KiB",
    ] + (["wall_clock_seconds"] if args.wall_clock else [])
    header = ["method", "method_order", "target", "target_label", "target_order", "n_seeds"]
    header += [f"{m}_s{s}" for m in METRICS for s in seeds]
    header += [f"{m}_{st}" for m in METRICS for st in STATS]
    header += budget_cols
    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in records:
            row = [r["method"], r["method_order"], r["target"], r["target_label"], r["target_order"], r["n_seeds"]]
            row += [r["per_seed"][str(s)][m] for m in METRICS for s in seeds]
            row += [r["aggregate"][m][st] for m in METRICS for st in STATS]
            row += ["" if r["budget"].get(c) is None else r["budget"][c] for c in budget_cols]
            w.writerow(row)

    meta = {
        "seeds": seeds,
        "metrics": list(METRICS),
        "stats": list(STATS),
        "budget_columns": budget_cols,
        "definitions": __doc__.split("Definitions", 1)[1].split("A method / target", 1)[0].strip(),
        "methods": {m: {"project": METHODS[m][0], "results_dir": METHODS[m][1], "mode": METHODS[m][2]} for m in methods},
    }
    with open(args.out / "summary.json", "w") as f:
        json.dump({"meta": meta, "records": records}, f, indent=1)

    print(f"exported {len(records)} method/target records -> {args.out}/summary.csv, summary.json, per_seed.csv")
    by_method = {m: sum(r["method"] == m for r in records) for m in methods}
    for m, n in by_method.items():
        print(f"  {m:20s} {n:2d}/{len(TARGETS)} targets")
    if skipped:
        print("\nnot exported (missing / incomplete):")
        for m in methods:
            miss = [(t, why) for mm, t, why in skipped if mm == m]
            if miss:
                reasons = sorted({w for _, w in miss})
                print(f"  {m:20s} {len(miss)} target(s): {'; '.join(reasons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
