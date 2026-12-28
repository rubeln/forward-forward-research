#!/usr/bin/env python3
"""
Compare all projects of this workspace (everything except ``legacy/``) in three CSV tables.

A *project* is one variant of a project directory:

  <dir>_forward              results in ``results_comparison_forward/`` (or ``results/`` for the ff_* projects),
                             ``*_metrics_forward_forward.csv``, performance rows with ``mode == forward_forward``
  <dir>_forward_once         ``*_metrics_forward_once.csv`` in the same forward results dir, ``mode == forward_once``
  <dir>_adam_base            Adam-Base = Adam with mini-batches of 32 (the former online Adam is no longer compared):
                             ``results_comparison_adam_mb32/*_metrics_adam_mb32.csv``, ``mode == adam_mb32``
  <dir>_forward_noresidual   RGL-NoResidual: ``*_metrics_forward_forward_noresidual.csv``
  <dir>_forward_noskip       RGL-NoSkip: ``*_metrics_forward_forward_noskip.csv``
  <dir>_forward_noresidual_noskip   RGL-NoResidual-NoSkip: ``*_metrics_forward_forward_noresidual_noskip.csv``

Output (one row per dataset/target, one column group per project, empty cell = no data):

  comparison_error.csv    <project>_MAE, <project>_RMSE          (mean over the seeds)
  comparison_flops.csv    <project>_total_flops, <project>_inference_flops_per_sample
  comparison_memory.csv   <project>_model_state_bytes, <project>_peak_train_step_bytes

Seeds: the error columns are the mean over the seeds 42..46 (``--seeds``) that each entry (project / dataset / target)
actually has, so a method that was trained with only one, two or three seeds still gets its column.  The seeds that
were used are printed per project; entries whose seeds differ from the requested ones are therefore averaged over
fewer seeds than the others.  ``--common-seeds`` restricts every project of a dataset / target to the seeds that all
of them share (a strict same-seed comparison, possibly with fewer seeds).  An entry without any usable seed gets an
empty cell and is reported.  The per-seed rows of the metrics files are used, not their mean row.

Sources: ``<dir>/<results dir>/<Dataset>_<Target>_metrics_<mode>.csv`` and ``<dir>/performance/performance_summary.csv``.

Usage (from anywhere; this file lives in ``plots/`` next to the other plotting scripts):
    python3 plots/compare_algorithms.py
    python3 plots/compare_algorithms.py --out-dir plots/comparisons
"""

import argparse
import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent  # this file lives in <repo>/plots/

EXCLUDED_DIRS = {"legacy", "comparisons"}
FORWARD_RESULT_DIRS = ("results_comparison_forward", "results")  # first existing one wins
# metrics suffix (= performance ``mode``) -> variant name of the column (<dir>_<variant>)
FORWARD_VARIANTS = {
    "forward_forward": "forward",
    "forward_once": "forward_once",
    "forward_forward_noresidual": "forward_noresidual",
    "forward_forward_noskip": "forward_noskip",
    "forward_forward_noresidual_noskip": "forward_noresidual_noskip",
}
SEEDS = (42, 43, 44, 45, 46)  # seeds averaged in the error table
# adam-type modes -> their results dir (metrics suffix = mode) and variant name (Adam-Base = the B=32 variant)
ADAM_VARIANTS = {"adam_mb32": "adam_base"}
ADAM_RESULT_DIRS = {"adam_mb32": "results_comparison_adam_mb32"}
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
# project columns in output order (<dir>_<variant>); unlisted projects go last
PROJECT_ORDER = (
    "fo_basic_forward_once",
    "fo_rct_forward_once",
    "ff_residual_goodness_landscape_forward",
    "fo_basic_adam_base",
    # controls
    "ff_residual_goodness_landscape_forward_noresidual",
    "ff_residual_goodness_landscape_forward_noskip",
    "ff_residual_goodness_landscape_forward_noresidual_noskip",
)
VARIANT_ORDER = (
    "forward",
    "forward_once",
    "forward_noresidual",
    "forward_noskip",
    "forward_noresidual_noskip",
    "adam_base",
)

# output file -> [(column in performance_summary.csv, fallback column)]
PERF_TABLES = {
    "comparison_flops.csv": [("total_flops", None), ("inference_flops_per_sample", None)],
    "comparison_memory.csv": [
        ("model_state_bytes", None),
        ("peak_train_step_bytes", "peak_train_bytes"),
    ],  # ff_* projects name it so
}


def split_tag(tag: str) -> tuple:
    """``<Dataset>_<Target>`` -> (dataset, target)."""
    for d in KNOWN_DATASETS:
        if tag.startswith(d + "_"):
            return d, tag[len(d) + 1 :]
    return tag, ""


def project_dirs(root: Path):
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")) or d.name in EXCLUDED_DIRS:
            continue
        if any((d / n).is_dir() for n in (*FORWARD_RESULT_DIRS, *ADAM_RESULT_DIRS.values(), "performance")):
            yield d


def read_seed_rows(path: Path) -> dict:
    """{seed: {"MAE", "RMSE"}} from the per-seed rows of a metrics file (the mean / std rows are not used)."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                seed = int(row.get("index", ""))
            except ValueError:  # mean / std rows
                continue
            rmse = row.get("RMSE") or (str(float(row["MSE"]) ** 0.5) if row.get("MSE") else "")
            mae = row.get("MAE", "")
            if mae and rmse:
                out[seed] = {"MAE": float(mae), "RMSE": float(rmse)}
    return out


def variant_of_mode(mode):
    """Column variant of a performance row's ``mode``; None for modes that are not a column (none at present)."""
    return ADAM_VARIANTS.get(mode) or FORWARD_VARIANTS.get(mode)


def collect_metrics(d: Path) -> dict:
    """{variant: {tag: {seed: {"MAE":..., "RMSE":...}}}} for one project directory."""
    out = {}
    forward_dir = next((d / n for n in FORWARD_RESULT_DIRS if (d / n).is_dir()), None)
    if forward_dir:
        for suffix, variant in FORWARD_VARIANTS.items():
            found = {}
            for path in forward_dir.glob(f"*_metrics_{suffix}.csv"):
                tag = path.name[: -len(f"_metrics_{suffix}.csv")]
                if rows := read_seed_rows(path):
                    found[tag] = rows
            if found:
                out[variant] = found
    for mode, dirname in ADAM_RESULT_DIRS.items():
        if (d / dirname).is_dir():
            found = {}
            for path in (d / dirname).glob(f"*_metrics_{mode}.csv"):
                tag = path.name[: -len(f"_metrics_{mode}.csv")]
                if rows := read_seed_rows(path):
                    found[tag] = rows
            if found:
                out[ADAM_VARIANTS[mode]] = found
    return out


def mean_over_seeds(per_tag: dict, seeds_for) -> tuple:
    """({tag: {"MAE": mean, "RMSE": mean}}, {tag: [seeds used]}); ``seeds_for(tag)`` lists the wanted seeds of a tag.
    Per tag the mean is over those of them that the entry has; tags without any are left out."""
    out, used = {}, {}
    for tag, rows in per_tag.items():
        use = [s for s in seeds_for(tag) if s in rows]
        if use:
            used[tag] = use
            out[tag] = {
                "MAE": sum(rows[s]["MAE"] for s in use) / len(use),
                "RMSE": sum(rows[s]["RMSE"] for s in use) / len(use),
            }
    return out, used


def collect_performance(d: Path) -> dict:
    """{variant: {tag: row}}; the directory defines the project, not the file's ``project`` column."""
    path = d / "performance" / "performance_summary.csv"
    out = {}
    if not path.exists():
        return out
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            variant = variant_of_mode(row.get("mode"))
            if variant is None:  # control run, not a column of this comparison
                continue
            out.setdefault(variant, {})[f"{row['dataset']}_{row['output']}"] = row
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
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="repository root that holds the project directories (default: this file's parent folder)",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="seeds averaged in the error table (default: 42 43 44 45 46); an entry is averaged over those it has",
    )
    ap.add_argument(
        "--common-seeds",
        action="store_true",
        help="per dataset / target, average every project over the seeds that all projects with data share",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output folder (default: <this file's folder>/comparisons, i.e. plots/comparisons)",
    )
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = Path(__file__).resolve().parent / "comparisons"

    raw, perf, projects = {}, {}, []
    for d in project_dirs(args.root):
        m, p = collect_metrics(d), collect_performance(d)
        for variant in VARIANT_ORDER:
            if variant in m or variant in p:
                name = f"{d.name}_{variant}"
                projects.append(name)
                raw[name], perf[name] = m.get(variant, {}), p.get(variant, {})
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seeds = sorted(set(args.seeds))
    print(f"seeds requested for the error columns: {seeds}" + ("  (--common-seeds)" if args.common_seeds else ""))

    def seeds_for(tag: str) -> list:
        if not args.common_seeds:
            return seeds
        shared = [set(per_tag[tag]) for per_tag in raw.values() if tag in per_tag]
        return sorted(set(seeds).intersection(*shared)) if shared else []

    metrics, used = {}, {}
    for name, per_tag in raw.items():
        metrics[name], used[name] = mean_over_seeds(per_tag, seeds_for)
        for tag in sorted(set(per_tag) - set(metrics[name])):
            print(f"  WARNING {name} {tag}: none of the requested seeds available -> left empty")

    projects.sort(
        key=lambda name: PROJECT_ORDER.index(name) if name in PROJECT_ORDER else len(PROJECT_ORDER)
    )

    print("Projects:")
    for name in projects:
        print(
            f"  {name:<50s} metrics: {len(metrics[name]):>2d} datasets   "
            f"performance: {len(perf[name]):>2d} datasets"
        )
        counts = {}
        for tag_seeds in used[name].values():
            counts[tuple(tag_seeds)] = counts.get(tuple(tag_seeds), 0) + 1
        for tag_seeds, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            flag = "" if list(tag_seeds) == seeds else "   <- fewer than requested"
            print(f"      error mean over seeds {list(tag_seeds)}: {n} datasets{flag}")

    tags = sorted({t for name in projects for t in (*metrics[name], *perf[name])}, key=split_tag)
    print("\nWritten:")
    write_table(
        args.out_dir / "comparison_error.csv",
        projects,
        [("MAE", lambda r: r["MAE"]), ("RMSE", lambda r: r["RMSE"])],
        metrics,
        tags,
    )
    for fname, cols in PERF_TABLES.items():
        columns = [
            (col, lambda r, c=col, fb=fallback: r.get(c) or (r.get(fb) if fb else "") or "")
            for col, fallback in cols
        ]
        write_table(args.out_dir / fname, projects, columns, perf, tags)


if __name__ == "__main__":
    main()
