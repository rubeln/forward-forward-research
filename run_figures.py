#!/usr/bin/env python3
"""
Regenerate every figure and table of the repository from the existing results.

1. Runs every ``fig_layer_error.py`` and ``fig_spectrum.py`` below the repo root (skipping ``legacy/``, hidden and
   virtualenv folders); each writes its ``summary.csv`` into ``plots/``.
2. Runs the plotting scripts in ``plots/`` in dependency order: ``compare_algorithms.py`` (comparison CSVs in
   ``comparisons/``), ``plot_comparison.py`` (table images), ``fig_layer1_share.py`` (layer-1 error ratio, reads the
   ``summary.csv`` files of step 1), ``fig_depth_collapse.py`` (reads the spectrum summaries and the ratio CSV) and
   ``make_summary_tables/make_summary_tables.py`` (LaTeX / Markdown tables, the four runs of the ``tables`` pipeline in
   ``run_all.py``).  The last one reads ``plots/summary/summary.csv``, which ``plots/export_summary.py`` writes (the
   ``export`` pipeline of ``run_all.py``); it is not regenerated here.

Each script runs with the interpreter that started this file and from its own folder. The scripts locate the repo
and their inputs relative to their own file, so the working directory does not matter. A failing script does not
stop the others; the exit code is non-zero if any script failed.

Usage:
    python3 run_figures.py
    .venv/bin/python run_figures.py      # use the project virtualenv
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGETS = {"fig_layer_error.py", "fig_spectrum.py"}
SKIP_DIRS = {"legacy", "venv", "__pycache__"}
# table runs of make_summary_tables (the ``tables`` pipeline of run_all.py), appended after the plotting scripts
SUMMARY_TABLE_ARGS = [
    ["--ref", "FF-Base", "--tag", "all"],
    ["--methods", "Adam-Base,Adam-Base-MB32", "--ref", "Adam-Base", "--tag", "adam_batch"],
    ["--methods", "Adam-Base,FF-Base,FF-RCT,FF-RGL,FF-RGL-Val", "--ref", "FF-RGL", "--tag", "rgl_val"],
    [
        "--methods",
        "FF-RGL,FF-RGL-NoResidual,FF-RGL-NoSkip,FF-RGL-NoResidual-NoSkip",
        "--ref",
        "FF-RGL",
        "--tag",
        "rgl_bridge",
    ],
]
FINAL_SCRIPTS = [  # plotting scripts in dependency order: (path relative to the repo root, arguments)
    ("plots/compare_algorithms.py", []),
    ("plots/plot_comparison.py", []),
    ("plots/fig_layer1_share.py", []),
    ("plots/fig_depth_collapse.py", []),
    *[("plots/make_summary_tables/make_summary_tables.py", args) for args in SUMMARY_TABLE_ARGS],
]


def find_scripts() -> list[Path]:
    found = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        found += [Path(dirpath) / f for f in filenames if f in TARGETS]
    return sorted(found)


def run(script: Path, args: list[str] | None = None) -> tuple[str, int, float]:
    args = args or []
    label = " ".join([script.relative_to(ROOT).as_posix(), *args])
    print(f"\n{'=' * 78}\n  {label}\n{'=' * 78}", flush=True)
    t0 = time.time()
    code = subprocess.run([sys.executable, script.name, *args], cwd=script.parent).returncode
    return label, code, time.time() - t0


def main() -> int:
    scripts = find_scripts()
    if not scripts:
        print("No fig_layer_error.py or fig_spectrum.py scripts found.")
        return 1

    results = [run(s) for s in scripts]
    results += [run(ROOT / name, args) for name, args in FINAL_SCRIPTS]

    print(f"\n{'=' * 78}\n  Summary\n{'=' * 78}")
    for label, code, secs in results:
        print(f"  {'OK    ' if code == 0 else 'FAILED'}  {secs:8.1f}s  {label}")
    return int(any(code for _, code, _ in results))


if __name__ == "__main__":
    sys.exit(main())
