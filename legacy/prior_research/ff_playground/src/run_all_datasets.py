#!/usr/bin/env python3
"""Run createPairs.py -> main.py -> predict.py back-to-back for every built-in dataset.

For each dataset key this:
  1. Regenerates dataset_double_random_different_num_labeled_multiple/ via createPairs.py.
  2. Trains the model via main.py (using a temporary copy of config.yml with
     dataset_params.original_dataset_path set to that dataset).
  3. Evaluates the trained model(s) via predict.py for every (num_labeled, split)
     combination configured in config.yml.

Each step is run synchronously (the script waits for one to finish before starting the
next), so once the script itself finishes, Saves/results/ and Saves/results_comparison/
are populated for every processed dataset.

Usage (run from anywhere; the script chdir's into ff_playground/src/ itself):
    python run_all_datasets.py
    python run_all_datasets.py --datasets airfoil diabetes concrete
"""
import argparse
import copy
import os
import subprocess
import sys

import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

from legacy.prior_research.ff_playground.src.utils.datasets import APPROACH_NAMES, get_approach_name, get_output_names  # noqa: E402

BASE_CONFIG_PATH = os.path.join("..", "config.yml")
TEMP_CONFIG_PATH = "config_run_all_datasets.yml"


def run(cmd):
    """Run a subprocess to completion, raising if it fails."""
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=SCRIPT_DIR)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}")


def add_arguments():
    ap = argparse.ArgumentParser(description="Run createPairs/main/predict for every dataset.")
    ap.add_argument("--datasets", nargs="+", default=list(APPROACH_NAMES.keys()),
                    help="Dataset keys to process (default: all built-in keys: "
                         + ", ".join(APPROACH_NAMES.keys()) + ").")
    ap.add_argument("--python", default=sys.executable,
                    help="Python executable used for the createPairs/main/predict subprocess calls.")
    ap.add_argument("--config", dest="base_config", default=BASE_CONFIG_PATH,
                    help="Base config.yml to derive per-dataset temp configs from.")
    return ap.parse_args()


def main():
    args = add_arguments()

    with open(args.base_config, "r") as f:
        base_config = yaml.safe_load(f)

    num_labeled_samples = base_config["dataset_params"]["num_labeled_samples"]
    num_splits = base_config["dataset_params"]["num_splits"]
    save_dir = base_config["logging_params"]["save_dir"]

    failures = []

    for dataset in args.datasets:
        print(f"\n{'=' * 80}\nDataset: {dataset}\n{'=' * 80}")

        # Per-dataset temp config so the user's real config.yml is never overwritten.
        config = copy.deepcopy(base_config)
        config["dataset_params"]["original_dataset_path"] = dataset
        with open(TEMP_CONFIG_PATH, "w") as f:
            yaml.dump(config, f)

        try:
            run([args.python, "createPairs.py", "--csv_path", dataset])
            run([args.python, "main.py", "--config", TEMP_CONFIG_PATH])

            # Multi-output datasets (e.g. energy_efficiency) train separate
            # approaches per output; evaluate every one of them instead of just the first.
            for output_name in get_output_names(dataset):
                approach = get_approach_name(dataset, output_name)
                for i in num_labeled_samples:
                    for j in range(num_splits):
                        run([args.python, "predict.py",
                            "--config", TEMP_CONFIG_PATH,
                            "--save_dir", save_dir,
                            "--approach", approach,
                            "--num_labeled", str(i),
                            "--split", str(j)])
        except Exception as exc:
            print(f"[{dataset}] FAILED: {exc}")
            failures.append(dataset)
        finally:
            if os.path.exists(TEMP_CONFIG_PATH):
                os.remove(TEMP_CONFIG_PATH)

    print("\n" + "=" * 80)
    if failures:
        print(f"Finished with failures for: {', '.join(failures)}")
        sys.exit(1)
    else:
        print(f"Finished successfully for all {len(args.datasets)} dataset(s).")
        print(f"Check {os.path.join(save_dir, 'results')} and "
              f"{os.path.join(save_dir, 'results_comparison')} for output.")


if __name__ == "__main__":
    main()
