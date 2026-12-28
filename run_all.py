#!/usr/bin/env python3
"""
Run the data-generation, training, prediction and analysis steps of the repository.

Each step runs from its own directory (paths in the scripts are relative to it) with the interpreter that started
this file.  A failing step does not stop the others; failures are listed at the end and reflected in the exit code.

Pipelines (``--projects`` selects them by name, default = the three main methods):

  main       fo_rct, ff_residual_goodness_landscape (RGL), fo_basic  (generate -> train -> predict)
  controls   fo_basic_mb32       Adam-Base with mini-batches of 32 (``fo_basic`` ``--modes adam_mb32``)
             rgl_val             FF-RGL with a validation holdout carved out of the training portion (``--val-split``);
                                 the main RGL and the ablations below fit on the whole 80 % training portion
             rgl_noresidual      RGL-NoResidual: every layer trained on y, output = mean of the layer readouts
             rgl_noskip          RGL-NoSkip: layers > 1 without the raw input
             rgl_noresidual_noskip  RGL-NoResidual-NoSkip: both of the above at once
  analysis   export             plots/export_summary.py  -> plots/summary/ (all methods, all common seeds)
             tables             plots/make_summary_tables/make_summary_tables.py (main table, Adam batch size, RGL fit set, RGL bridge)

``--include-controls`` adds the controls and the analysis pipelines to the selection.  The controls reuse the RGL data
files of the main pipeline (``generate_data.py``); they write their own files and never overwrite the main results.

Multi-seed: every training step is run for the seeds FIRST, FIRST+1, ..., FIRST+N-1 (FIRST = --first-seed, default SEED = 42;
N = --seeds, default 5), each on its own 80/20 split; ``predict`` reports per-seed MAE/RMSE plus mean and std.  The base seed keeps the legacy
file names, the other seeds get an ``_s<seed>`` suffix.  FLOPs/memory (``performance/``) are only recorded for the base
seed.  The analysis steps take no ``--seeds``: they use the seeds that every trained method has (see
``plots/export_summary.py``), so the tables and figures always compare the same seeds.

Usage:
    python3 run_all.py                              # the three main methods, 5 seeds
    python3 run_all.py --seeds 3 --include-controls # main + controls + analysis
    python3 run_all.py --projects rgl_noskip --seeds 3
    python3 run_all.py --first-seed 45 --seeds 2    # only seeds 45 and 46 (one-off run, nothing is saved globally)
    python3 run_all.py --projects export,tables     # analysis only (no training)
    python3 run_all.py --dry-run --include-controls # print the commands
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42  # default first seed; the same value as generate_data.SEED / fo_basic / fo_rct
RGL = "ff_residual_goodness_landscape"
ALL_DATASETS = (
    "California_Housing,Diabetes,Energy_Efficiency,Superconductivity,Concrete,Airfoil,"
    "Wine_Quality,Bike_Sharing,Auto_MPG,Appliances_Energy,Machine_Tool_Wear,UJIIndoorLoc"
)


@dataclass
class Step:
    cwd: str  # directory relative to the repository root
    script: str  # script relative to cwd
    args: list = field(default_factory=list)
    seeds: bool = True  # append ``--seeds N`` (training / prediction steps)
    stage: str = "train"  # generate | train | predict | analysis


def build_pipelines(noresidual_readout: str) -> dict:
    """name -> (group, [Step]) ; the order of this dict is the order of execution."""
    return {
        "fo_rct": ("main", [Step("fo_rct", "train.py"), Step("fo_rct", "predict.py", stage="predict")]),
        RGL: (
            "main",
            [
                Step(RGL, "generate_data.py", stage="generate"),
                Step(RGL, "train.py"),
                Step(RGL, "predict.py", stage="predict"),
            ],
        ),
        "fo_basic": (
            "main",
            [
                Step("fo_basic", "forward_once_regression_multiple.py"),
                Step("fo_basic", "predict.py", stage="predict"),
            ],
        ),
        "fo_basic_mb32": (
            "control",
            [
                Step(
                    "fo_basic",
                    "forward_once_regression_multiple.py",
                    ["--modes", "adam_mb32", "--datasets", ALL_DATASETS],
                ),
                Step("fo_basic", "predict.py", ["--modes", "adam_mb32"], stage="predict"),
            ],
        ),
        "rgl_val": (
            "control",
            [
                Step(RGL, "train.py", ["--val-split", "--datasets", ALL_DATASETS]),
                Step(RGL, "predict.py", ["--val-split", "--datasets", ALL_DATASETS], stage="predict"),
            ],
        ),
        "rgl_noresidual": (
            "control",
            [
                Step(
                    RGL,
                    "train.py",
                    ["--variant", "noresidual", "--noresidual-readout", noresidual_readout, "--datasets", ALL_DATASETS],
                ),
                Step(RGL, "predict.py", ["--variant", "noresidual"], stage="predict"),
            ],
        ),
        "rgl_noskip": (
            "control",
            [
                Step(RGL, "train.py", ["--variant", "noskip", "--datasets", ALL_DATASETS]),
                Step(RGL, "predict.py", ["--variant", "noskip"], stage="predict"),
            ],
        ),
        "rgl_noresidual_noskip": (
            "control",
            [
                Step(
                    RGL,
                    "train.py",
                    [
                        "--variant",
                        "noresidual_noskip",
                        "--noresidual-readout",
                        noresidual_readout,
                        "--datasets",
                        ALL_DATASETS,
                    ],
                ),
                Step(RGL, "predict.py", ["--variant", "noresidual_noskip"], stage="predict"),
            ],
        ),
        "export": (
            "analysis",
            [Step(".", "plots/export_summary.py", seeds=False, stage="analysis")],
        ),
        "tables": (
            "analysis",
            [
                Step(".", "plots/make_summary_tables/make_summary_tables.py", ["--ref", "FF-Base", "--tag", "all"], False, "analysis"),
                Step(
                    ".",
                    "plots/make_summary_tables/make_summary_tables.py",
                    ["--methods", "Adam-Base,Adam-Base-MB32", "--ref", "Adam-Base", "--tag", "adam_batch"],
                    False,
                    "analysis",
                ),
                Step(
                    ".",
                    "plots/make_summary_tables/make_summary_tables.py",
                    [
                        "--methods",
                        "Adam-Base,FF-Base,FF-RCT,FF-RGL,FF-RGL-Val",
                        "--ref",
                        "FF-RGL",
                        "--tag",
                        "rgl_val",
                    ],
                    False,
                    "analysis",
                ),
                Step(
                    ".",
                    "plots/make_summary_tables/make_summary_tables.py",
                    [
                        "--methods",
                        "FF-RGL,FF-RGL-NoResidual,FF-RGL-NoSkip,FF-RGL-NoResidual-NoSkip",
                        "--ref",
                        "FF-RGL",
                        "--tag",
                        "rgl_bridge",
                    ],
                    False,
                    "analysis",
                ),
            ],
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--projects",
        help="comma-separated pipelines to run (default: the main three; see the list above)",
    )
    ap.add_argument(
        "--include-controls",
        action="store_true",
        help="add the control pipelines and the analysis pipelines (export, tables) to the selection",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="number of seeds per training method (FIRST, FIRST+1, ...), passed to every generate/train/predict step (default: 5)",
    )
    ap.add_argument(
        "--first-seed",
        dest="first_seed",
        type=int,
        default=SEED,
        help="first seed of the run (default: 42). Passed to the child processes as FF_FIRST_SEED for this run only, "
        "so e.g. --first-seed 45 --seeds 2 trains seeds 45 and 46",
    )
    ap.add_argument(
        "--skip-generate",
        action="store_true",
        help="reuse the existing data/ files (they must have been generated with at least --seeds seeds)",
    )
    ap.add_argument(
        "--noresidual-readout",
        choices=("mean", "last"),
        default="mean",
        help="readout of rgl_noresidual and rgl_noresidual_noskip: mean of the layer readouts (default) or the last layer's",
    )
    ap.add_argument("--dry-run", action="store_true", help="only print what would run")
    args = ap.parse_args()

    if args.seeds < 1:
        ap.error("--seeds must be >= 1")
    env = {**os.environ, "FF_FIRST_SEED": str(args.first_seed)}
    if args.first_seed != SEED:
        print(f"Seeds: {args.first_seed}..{args.first_seed + args.seeds - 1} (FF_FIRST_SEED={args.first_seed})")

    pipelines = build_pipelines(args.noresidual_readout)
    main_names = [n for n, (g, _) in pipelines.items() if g == "main"]
    if args.projects:
        wanted = [p.strip() for p in args.projects.split(",")]
        unknown = set(wanted) - set(pipelines)
        if unknown:
            ap.error(f"unknown pipeline(s) {sorted(unknown)}; choices: {list(pipelines)}")
    else:
        wanted = list(main_names)
    if args.include_controls:
        wanted += [n for n, (g, _) in pipelines.items() if g in ("control", "analysis") and n not in wanted]
    selected = [n for n in pipelines if n in wanted]  # execution order = definition order

    results = []
    for name in selected:
        _, steps = pipelines[name]
        for step in steps:
            if step.stage == "generate" and args.skip_generate:
                continue
            cmd = [sys.executable, step.script, *step.args]
            if step.seeds:
                cmd += ["--seeds", str(args.seeds)]
            label = f"{name}: {step.cwd}/{step.script} {' '.join(cmd[2:])}".strip()
            print(f"\n{'=' * 78}\n  {label}\n{'=' * 78}", flush=True)
            if args.dry_run:
                continue
            t0 = time.time()
            code = subprocess.run(cmd, cwd=ROOT / step.cwd, env=env).returncode
            results.append((label, code, time.time() - t0))

    if results:
        print(f"\n{'=' * 78}\n  Summary\n{'=' * 78}")
        for label, code, secs in results:
            print(f"  {'OK    ' if code == 0 else 'FAILED'}  {secs:8.1f}s  {label}")
    return int(any(code for _, code, _ in results))


if __name__ == "__main__":
    sys.exit(main())
