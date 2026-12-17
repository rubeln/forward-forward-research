#!/usr/bin/env python3
"""
Run the data-generation, training and prediction scripts of every project outside ``legacy/``.

Each script runs from its own project directory (paths in the scripts are relative to it) with
the interpreter that started this file, in the order generate -> train -> predict. A failing step
does not stop the others; failures are listed at the end and reflected in the exit code.

Multi-seed: every method is retrained from scratch for each of the seeds SEED, SEED+1, ...,
SEED+N-1 (SEED = 42; N = --seeds, default 5), each on its own 80/20 split, and ``predict`` reports
per-seed MAE/RMSE plus mean and std over the seeds. The base seed keeps the legacy file names,
the other seeds get an ``_s<seed>`` suffix. Training time therefore grows linearly with --seeds.
FLOPs/memory (``performance/``) are only recorded for the base seed.

Usage:
    python3 run_all.py                       # 5 seeds per method
    python3 run_all.py --seeds 1             # legacy single run
    python3 run_all.py --projects fo_basic,fo_local_residual_cascade
    python3 run_all.py --skip-generate --dry-run
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# project -> [(stage, script, extra args)]
PIPELINES = {
    # "ff_distance_aware_neg_sampling": [
    #     ("generate", "1_generate_ff_data.py", []),
    #     ("train", "2_train_ff_regression.py", []),
    #     ("predict", "3_predict.py", [])],
    # "ff_res_distance_aware_neg_sampling": [
    #     ("generate", "1_generate_ff_data.py", []),
    #     ("train", "2_train_ff_regression.py", []),
    #     ("predict", "3_predict.py", [])],
    # "ff_residual_goodness_landscape": [
    #     ("generate", "generate_data.py", []),
    #     ("train", "train.py", []),
    #     ("predict", "predict.py", [])],
    # "ff_residual_goodness_landscape_opt": [
    #         ("generate", "generate_data.py", []),
    #         ("train", "train.py", []),
    #         ("predict", "predict.py", [])],
    # "fo_basic": [
    #     ("train", "forward_once_regression_multiple.py", []),
    #     ("predict", "predict.py", [])],
    # "fo_basic_optimized": [ # put to legacy
    #     ("train", "forward_once_regression_multiple_optimized_LR.py", []),
    #     ("predict", "predict.py", [])],
    "fo_local_residual_cascade": [
        ("train", "train.py", []),
        ("predict", "predict.py", [])],
    "adam_local_residual_cascade": [
        ("train", "train.py", []),
        ("predict", "predict.py", [])],
    "fo_progressive_residual_regression": [
        ("train", "forward_progr_res_reg.py", []),   # trains forward_once and adam by default
        ("predict", "predict.py", ["--modes", "forward_forward,adam"])],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects", help="comma-separated subset of projects (default: all)")
    ap.add_argument("--seeds", type=int, default=5,
                    help="number of seeds per method (SEED, SEED+1, ...), passed to every stage (default: 5)")
    ap.add_argument("--skip-generate", action="store_true",
                    help="reuse the existing data/ files (they must have been generated with at least --seeds seeds)")
    ap.add_argument("--dry-run", action="store_true", help="only print what would run")
    args = ap.parse_args()

    if args.seeds < 1:
        ap.error("--seeds must be >= 1")

    wanted = {p.strip() for p in args.projects.split(",")} if args.projects else set(PIPELINES)
    unknown = wanted - set(PIPELINES)
    if unknown:
        ap.error(f"unknown project(s) {sorted(unknown)}; choices: {sorted(PIPELINES)}")

    results = []
    for project, steps in PIPELINES.items():
        if project not in wanted:
            continue
        for stage, script, extra in steps:
            if stage == "generate" and args.skip_generate:
                continue
            cmd = [sys.executable, script, *extra, "--seeds", str(args.seeds)]
            label = f"{project}/{script} {' '.join(cmd[2:])}".strip()
            print(f"\n{'=' * 78}\n  {label}\n{'=' * 78}", flush=True)
            if args.dry_run:
                continue
            t0 = time.time()
            code = subprocess.run(cmd, cwd=ROOT / project).returncode
            results.append((label, code, time.time() - t0))

    if results:
        print(f"\n{'=' * 78}\n  Summary\n{'=' * 78}")
        for label, code, secs in results:
            print(f"  {'OK    ' if code == 0 else 'FAILED'}  {secs:8.1f}s  {label}")
    return int(any(code for _, code, _ in results))


if __name__ == "__main__":
    sys.exit(main())
