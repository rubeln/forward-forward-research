#!/usr/bin/env python3
"""
Compare all projects of this workspace (everything except ``legacy/``) in three CSV tables.

A *project* is one variant of a project directory:

  <dir>_forward       results in ``results_comparison_forward/`` (or ``results/`` for the ff_* projects),
                      ``*_metrics_forward_forward.csv``, performance rows whose ``mode`` is not ``adam``/``forward_once``
  <dir>_forward_once  ``*_metrics_forward_once.csv`` in the same forward results dir, performance rows with
                      ``mode == forward_once``
  <dir>_adam          results in ``results_comparison_adam/``, performance rows with ``mode == adam``

Output (one row per dataset/target, one column group per project, empty cell = no data):

  comparison_error.csv    <project>_MAE, <project>_RMSE          (mean over the runs)
  comparison_flops.csv    <project>_total_flops, <project>_inference_flops_per_sample
  comparison_memory.csv   <project>_model_state_bytes, <project>_peak_train_step_bytes

Sources: ``<dir>/<results dir>/<Dataset>_<Target>_metrics_<mode>.csv`` ("mean" row) and
``<dir>/performance/performance_summary.csv``.  Stale ``*_metrics_adam.csv`` files inside a
forward results dir are ignored; the adam dir only contributes ``*_metrics_adam.csv``.

Usage:
    python3 compare_algorithms.py
    python3 compare_algorithms.py --out-dir comparisons
"""

import argparse
import csv
from pathlib import Path

EXCLUDED_DIRS = {"legacy", "comparisons"}
FORWARD_RESULT_DIRS = ("results_comparison_forward", "results")   # first existing one wins
ADAM_RESULT_DIR = "results_comparison_adam"
FORWARD_VARIANTS = {"forward_forward": "forward", "forward_once": "forward_once"}  # metrics suffix / perf mode -> variant
KNOWN_DATASETS = ("California_Housing", "Diabetes", "Energy_Efficiency", "Superconductivity",
                  "Concrete", "Airfoil", "Wine_Quality", "Bike_Sharing", "Auto_MPG",
                  "Appliances_Energy", "Machine_Tool_Wear", "UJIIndoorLoc")
# project columns in output order (<dir>_<variant>); unlisted projects go last
PROJECT_ORDER = ("fo_basic_forward_once", "fo_rct_forward_once",
                 "ff_residual_goodness_landscape_forward", "fo_basic_adam")

# output file -> [(column in performance_summary.csv, fallback column)]
PERF_TABLES = {
    "comparison_flops.csv": [("total_flops", None),
                             ("inference_flops_per_sample", None)],
    "comparison_memory.csv": [("model_state_bytes", None),
                              ("peak_train_step_bytes", "peak_train_bytes")],  # ff_* projects name it so
}


def split_tag(tag: str) -> tuple:
    """``<Dataset>_<Target>`` -> (dataset, target)."""
    for d in KNOWN_DATASETS:
        if tag.startswith(d + "_"):
            return d, tag[len(d) + 1:]
    return tag, ""


def project_dirs(root: Path):
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")) or d.name in EXCLUDED_DIRS:
            continue
        if any((d / n).is_dir() for n in (*FORWARD_RESULT_DIRS, ADAM_RESULT_DIR, "performance")):
            yield d


def read_mean_row(path: Path) -> dict:
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("index") == "mean":
                rmse = row.get("RMSE") or (str(float(row["MSE"]) ** 0.5) if row.get("MSE") else "")
                return {"MAE": row.get("MAE", ""), "RMSE": rmse}
    return {}


def variant_of_mode(mode) -> str:
    return "adam" if mode == "adam" else FORWARD_VARIANTS.get(mode, "forward")


def collect_metrics(d: Path) -> dict:
    """{variant: {tag: {"MAE":..., "RMSE":...}}} for one project directory."""
    out = {}
    forward_dir = next((d / n for n in FORWARD_RESULT_DIRS if (d / n).is_dir()), None)
    if forward_dir:
        for suffix, variant in FORWARD_VARIANTS.items():
            found = {}
            for path in forward_dir.glob(f"*_metrics_{suffix}.csv"):
                tag = path.name[: -len(f"_metrics_{suffix}.csv")]
                if tag not in found and (row := read_mean_row(path)):
                    found[tag] = row
            if found:
                out[variant] = found
    if (d / ADAM_RESULT_DIR).is_dir():
        out["adam"] = {
            path.name[: -len("_metrics_adam.csv")]: row
            for path in (d / ADAM_RESULT_DIR).glob("*_metrics_adam.csv")
            if (row := read_mean_row(path))}
    return out


def collect_performance(d: Path) -> dict:
    """{variant: {tag: row}}; the directory defines the project, not the file's ``project`` column."""
    path = d / "performance" / "performance_summary.csv"
    out = {}
    if not path.exists():
        return out
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(variant_of_mode(row.get("mode")), {})[f"{row['dataset']}_{row['output']}"] = row
    return out


def write_table(path: Path, projects: list, columns: list, data: dict, tags: list) -> None:
    """columns: [(header suffix, getter(row) -> value)], data: {project: {tag: row}}."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "target"] + [f"{p}_{name}" for p in projects for name, _ in columns])
        for tag in tags:
            row = list(split_tag(tag))
            for p in projects:
                src = data[p].get(tag)
                row += [get(src) if src else "" for _, get in columns]
            w.writerow(row)
    print(f"  {path}  ({len(tags)} rows x {len(projects)} projects)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out-dir", type=Path, default=Path("comparisons"))
    args = ap.parse_args()

    metrics, perf, projects = {}, {}, []
    for d in project_dirs(args.root):
        m, p = collect_metrics(d), collect_performance(d)
        for variant in ("forward", "forward_once", "adam"):
            if variant in m or variant in p:
                name = f"{d.name}_{variant}"
                projects.append(name)
                metrics[name], perf[name] = m.get(variant, {}), p.get(variant, {})
    args.out_dir.mkdir(parents=True, exist_ok=True)

    projects.sort(key=lambda name: PROJECT_ORDER.index(name) if name in PROJECT_ORDER else len(PROJECT_ORDER))

    print("Projects:")
    for name in projects:
        print(f"  {name:<50s} metrics: {len(metrics[name]):>2d} datasets   "
              f"performance: {len(perf[name]):>2d} datasets")

    tags = sorted({t for name in projects for t in (*metrics[name], *perf[name])}, key=split_tag)
    print("\nWritten:")
    write_table(args.out_dir / "comparison_error.csv", projects,
                [("MAE", lambda r: r["MAE"]), ("RMSE", lambda r: r["RMSE"])], metrics, tags)
    for fname, cols in PERF_TABLES.items():
        columns = [(col, lambda r, c=col, fb=fallback: r.get(c) or (r.get(fb) if fb else "") or "")
                   for col, fallback in cols]
        write_table(args.out_dir / fname, projects, columns, perf, tags)


if __name__ == "__main__":
    main()
