#!/usr/bin/env bash
# Regenerates the figures/aggregates of Chapter 4 (plotting code only, NO training) and copies them to the thesis img/.
# Usage (WSL):  bash plots/_thesis_sync.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=~/ff-venv/bin/python
THESIS="$(cd "$ROOT/../thesis/latex/tex" && pwd)"
D="$THESIS/img"

run() { echo "##### $1 / $2"; (cd "$ROOT/$1" && $PY "$2" 2>&1 | tail -3); }
run fo_basic fig_layer_error.py
run fo_basic fig_spectrum.py
run fo_rct fig_layer_error.py
run fo_rct fig_spectrum.py
run ff_residual_goodness_landscape/plotting fig_layer_error.py
run ff_residual_goodness_landscape/plotting fig_spectrum.py
run ff_residual_goodness_landscape/plotting fig_spectrum_init.py
for s in compare_algorithms.py plot_comparison.py fig_layer1_share.py fig_depth_collapse.py; do
  echo "##### plots/$s"; (cd "$ROOT/plots" && $PY "$s" 2>&1 | tail -12)
done
$PY "$ROOT/plots/thesis_numbers.py" "$D/comparisons" > /dev/null 2>&1 && echo "thesis_numbers ok"
$PY "$ROOT/plots/thesis_appendix.py" "$D/comparisons" > /dev/null 2>&1 && echo "thesis_appendix ok"

S="$ROOT/plots"
rm -rf "$D/layer_error/overlay" "$D/layer_error/collective" "$D/layer_error/per_dataset" "$D/spectrum/per_dataset"
mkdir -p "$D/layer_error/overlay" "$D/layer_error/collective" "$D/spectrum" "$D/depth_collapse" "$D/comparisons"
cp "$S/layer1_error_ratio/layer1_error_ratio.pdf" "$S/layer1_error_ratio/layer1_error_ratio.csv" "$D/layer_error/"
cp "$S/layer_error_fo_basic/overlay_forward_once.pdf" "$D/layer_error/overlay/overlay_ff_base.pdf"
cp "$S/layer_error_fo_basic/overlay_adam.pdf" "$D/layer_error/overlay/overlay_adambase.pdf"
cp "$S/layer_error_fo_rct/overlay_fo_rct.pdf" "$D/layer_error/overlay/overlay_ff_rct.pdf"
cp "$S/layer_error_ff_residual_goodness_landscape/overlay_forward_forward.pdf" "$D/layer_error/overlay/overlay_ff_rgl.pdf"
cp "$S/layer_error_fo_basic/collective_forward_once.pdf" "$D/layer_error/collective/collective_ff_base.pdf"
cp "$S/layer_error_fo_basic/collective_adam.pdf" "$D/layer_error/collective/collective_adambase.pdf"
cp "$S/layer_error_fo_rct/collective_fo_rct.pdf" "$D/layer_error/collective/collective_ff_rct.pdf"
cp "$S/layer_error_ff_residual_goodness_landscape/collective_forward_forward.pdf" "$D/layer_error/collective/collective_ff_rgl.pdf"
cp "$S/layer_error_fo_basic/summary.csv" "$D/layer_error/summary_ff_base_adambase.csv"
cp "$S/layer_error_fo_rct/summary.csv" "$D/layer_error/summary_ff_rct.csv"
cp "$S/layer_error_ff_residual_goodness_landscape/summary.csv" "$D/layer_error/summary_ff_rgl.csv"
for t in California_Housing_MedHouseVal Diabetes_Progress Energy_Efficiency_Heating_Load Energy_Efficiency_Cooling_Load Superconductivity_Critical_Temp Concrete_Compressive_Strength Airfoil_Sound_Pressure Wine_Quality_Quality Bike_Sharing_Count Auto_MPG_MPG Appliances_Energy_Appliances Machine_Tool_Wear_Vb UJIIndoorLoc_Longitude UJIIndoorLoc_Latitude; do
  for m in ff_base ff_rct ff_rgl adambase; do mkdir -p "$D/layer_error/per_dataset/$m" "$D/spectrum/per_dataset/$m"; done
  cp "$S/layer_error_fo_basic/${t}_forward_once.pdf" "$D/layer_error/per_dataset/ff_base/$t.pdf"
  cp "$S/layer_error_fo_basic/${t}_adam.pdf" "$D/layer_error/per_dataset/adambase/$t.pdf"
  cp "$S/layer_error_fo_rct/$t.pdf" "$D/layer_error/per_dataset/ff_rct/$t.pdf"
  cp "$S/layer_error_ff_residual_goodness_landscape/$t.pdf" "$D/layer_error/per_dataset/ff_rgl/$t.pdf"
  cp "$S/spectrum_fo_basic/${t}_forward_once.pdf" "$D/spectrum/per_dataset/ff_base/$t.pdf"
  cp "$S/spectrum_fo_basic/${t}_adam.pdf" "$D/spectrum/per_dataset/adambase/$t.pdf"
  cp "$S/spectrum_fo_rct/$t.pdf" "$D/spectrum/per_dataset/ff_rct/$t.pdf"
  cp "$S/ff_residual_goodness_landscape/fig_rgl_spectrum_$t.pdf" "$D/spectrum/per_dataset/ff_rgl/$t.pdf"
done
for m in ff_base ff_rct ff_rgl; do cp "$D/spectrum/per_dataset/$m/Concrete_Compressive_Strength.pdf" "$D/spectrum/${m}_Concrete_Compressive_Strength.pdf"; done
cp "$D/spectrum/per_dataset/adambase/Concrete_Compressive_Strength.pdf" "$D/spectrum/adam_basic_Concrete_Compressive_Strength.pdf"
head -1 "$S/spectrum_fo_basic/summary.csv" > "$D/spectrum/spectrum_summary_ff_base.csv"; grep '^forward_once' "$S/spectrum_fo_basic/summary.csv" >> "$D/spectrum/spectrum_summary_ff_base.csv"
head -1 "$S/spectrum_fo_basic/summary.csv" > "$D/spectrum/spectrum_summary_adambase.csv"; grep '^adam' "$S/spectrum_fo_basic/summary.csv" >> "$D/spectrum/spectrum_summary_adambase.csv"
cp "$S/spectrum_fo_rct/summary.csv" "$D/spectrum/spectrum_summary_ff_rct.csv"
cp "$S/ff_residual_goodness_landscape/fig_rgl_spectrum_summary.csv" "$D/spectrum/spectrum_summary_ff_rgl.csv"
cp "$S/ff_residual_goodness_landscape/fig_rgl_spectrum_init_summary.csv" "$D/spectrum/spectrum_summary_ff_rgl_init_relu_ln.csv"
cp "$S/depth_collapse/"* "$D/depth_collapse/"
cp "$S/comparisons/"*.csv "$D/comparisons/"
cp "$S/comparisons/tables/"*.png "$D/comparisons/"
echo SYNC-DONE
