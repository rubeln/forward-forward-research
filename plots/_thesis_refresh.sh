#!/usr/bin/env bash
# Re-run only the plotting/aggregation scripts (no training) that feed the thesis.
cd "$(dirname "$0")" || exit 1
PY=~/ff-venv/bin/python
for s in compare_algorithms.py plot_comparison.py fig_layer1_share.py fig_depth_collapse.py; do
  echo "##### $s"
  $PY "$s" 2>&1 | tail -40
done
