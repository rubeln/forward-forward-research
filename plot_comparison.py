"""Render the comparison CSVs in ``comparisons/`` as table images.

For every CSV and every metric in it, one table is drawn (rows: datasets,
columns: methods). FLOP counts are shown in millions, memory in kilobytes, and
every number is rounded to at most 2 decimals. Output PNGs are written to
``comparisons/tables/``.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
COMP_DIR = BASE_DIR / "comparisons"
OUT_DIR = COMP_DIR / "tables"

MILLION = 1e6
KILOBYTE = 1024

# CSV file -> (group title, metric column suffix -> (metric title, divisor))
CSV_SPECS = {
    "comparison_error.csv": (
        "Error",
        {"MAE": ("MAE", 1), "RMSE": ("RMSE", 1)},
    ),
    "comparison_flops.csv": (
        "FLOPs",
        {
            "total_flops": ("Total training FLOPs (millions)", MILLION),
            "inference_flops_per_sample": ("Inference FLOPs per sample", 1),
        },
    ),
    "comparison_memory.csv": (
        "Memory",
        {
            "model_state_bytes": ("Model state (KB)", KILOBYTE),
            "peak_train_step_bytes": ("Peak train-step memory (KB)", KILOBYTE),
        },
    ),
}

# <project dir>_<variant> -> table column label
PROJECT_LABELS = {
    "fo_basic_forward": "Forward-Once\nbaseline",
    "fo_basic_adam": "Adam\nbaseline",
    "fo_basic_optimized_forward": "Forward-Once\ntuned LR",
    "fo_basic_optimized_adam": "Adam\ntuned LR",
    "fo_progressive_residual_regression_forward": "Progressive\nResidual (FO)",
    "fo_progressive_residual_regression_adam": "Progressive\nResidual (Adam)",
    "fo_local_residual_cascade_forward": "Residual Cascade\nforward-only",
    "adam_local_residual_cascade_adam": "Residual Cascade\nAdam",
    "ff_distance_aware_neg_sampling_forward": "Distance-Aware\nNegatives (FF)",
    "ff_res_distance_aware_neg_sampling_forward": "Residual Distance-\nAware Neg. (FF)",
    "ff_residual_goodness_landscape_forward": "Goodness\nLandscape (FF)",
}


def fmt(value):
    if pd.isna(value):
        return "-"
    value = round(float(value), 2)
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def build_table(df, suffix, divisor=1):
    cols = [c for c in df.columns[2:] if c.endswith("_" + suffix)]
    table = df[cols].apply(pd.to_numeric, errors="coerce") / divisor
    table.columns = [c[: -len(suffix) - 1] for c in cols]
    table.index = df["dataset"].str.replace("_", " ") + " (" + df["target"].str.replace("_", " ") + ")"
    return table.dropna(how="all")


def pretty_method(name):
    if name in PROJECT_LABELS:
        return PROJECT_LABELS[name]
    name = name.replace("_forward", " (FF)").replace("_adam", " (Adam)")
    name = name.replace("_", " ")
    return name.replace(" (", "\n(", 1)


def draw_table(table, title, out_path):
    cell_text = [[fmt(v) for v in row] for row in table.to_numpy()]
    col_labels = [pretty_method(c) for c in table.columns]

    fig, ax = plt.subplots(figsize=(max(8, 1.9 * len(col_labels) + 3), 1.5 + 0.4 * len(table)))
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    tbl = ax.table(
        cellText=cell_text,
        rowLabels=list(table.index),
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.auto_set_column_width(list(range(len(col_labels))))
    tbl.scale(1, 1.5)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#34495e")
            cell.set_text_props(color="white", fontweight="bold")
            cell.set_height(cell.get_height() * 1.8)
        elif c == -1:
            cell.set_text_props(fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#ecf0f1")

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for csv_name, (group, metrics) in CSV_SPECS.items():
        df = pd.read_csv(COMP_DIR / csv_name)
        for suffix, (metric_title, divisor) in metrics.items():
            table = build_table(df, suffix, divisor)
            out_path = OUT_DIR / f"{csv_name[:-4]}_{suffix}.png"
            draw_table(table, f"{group}: {metric_title}", out_path)
            print(f"Saved {out_path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
