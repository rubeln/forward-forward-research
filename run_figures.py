#!/usr/bin/env python3
"""
Regenerate the layer-error and spectrum figures of every project, then plot the layer-1 error ratio.

Runs every ``fig_layer_error.py`` and ``fig_spectrum.py`` below the repo root (skipping ``legacy/``, hidden and
virtualenv folders), each with the interpreter that started this file and from its own folder. The scripts write
their output relative to their own location, so the working directory does not matter. A failing script does not
stop the others. Afterwards ``fig_layer1_share.py`` runs, reading the ``summary.csv`` files written above.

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
FINAL_SCRIPT = "fig_layer1_share.py"


def find_scripts() -> list[Path]:
    found = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        found += [Path(dirpath) / f for f in filenames if f in TARGETS]
    return sorted(found)


def run(script: Path) -> tuple[str, int, float]:
    label = script.relative_to(ROOT).as_posix()
    print(f"\n{'=' * 78}\n  {label}\n{'=' * 78}", flush=True)
    t0 = time.time()
    code = subprocess.run([sys.executable, script.name], cwd=script.parent).returncode
    return label, code, time.time() - t0


def main() -> int:
    scripts = find_scripts()
    if not scripts:
        print("No fig_layer_error.py or fig_spectrum.py scripts found.")
        return 1

    results = [run(s) for s in scripts]
    results.append(run(ROOT / FINAL_SCRIPT))

    print(f"\n{'=' * 78}\n  Summary\n{'=' * 78}")
    for label, code, secs in results:
        print(f"  {'OK    ' if code == 0 else 'FAILED'}  {secs:8.1f}s  {label}")
    return int(any(code for _, code, _ in results))


if __name__ == "__main__":
    sys.exit(main())
