"""Render the comparison CSVs in ``plots/comparisons/`` as table images.

For every CSV and every metric in it, one table is drawn (rows: datasets,
columns: methods). FLOP counts are shown in millions, memory in kilobytes, and
every number is rounded to at most 2 decimals. Only the projects in ``PROJECT_LABELS`` get a column; other columns of
the CSVs (e.g. moved projects) are ignored. Output PNGs are written to
``plots/comparisons/tables/``.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.transforms import Affine2D, Bbox

BASE_DIR = Path(__file__).resolve().parents[1]  # this file lives in <repo>/plots/
COMP_DIR = Path(__file__).resolve().parent / "comparisons"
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

# <project dir>_<variant> -> table column label (the controls are drawn too, after the main methods)
PROJECT_LABELS = {
    "fo_basic_forward_once": "FF-Base",
    "fo_rct_forward_once": "FF-RCT",
    "ff_residual_goodness_landscape_forward_noresidual": "FF-RGL-NoRes",
    "ff_residual_goodness_landscape_forward_noskip": "FF-RGL-NoSkip",
    "ff_residual_goodness_landscape_forward_noval": "FF-RGL-NoVal",
    "ff_residual_goodness_landscape_forward": "FF-RGL",
    "fo_basic_adam_base": "Adam-Base",
}


def fmt(value):
    if pd.isna(value):
        return "-"
    value = round(float(value), 2)
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def build_table(df, suffix, divisor=1):
    order = {name: i for i, name in enumerate(PROJECT_LABELS)}
    cols = sorted(
        (c for c in df.columns[2:] if c.endswith("_" + suffix) and c[: -len(suffix) - 1] in order),
        key=lambda c: order[c[: -len(suffix) - 1]],
    )
    table = df[cols].apply(pd.to_numeric, errors="coerce") / divisor
    table.columns = [c[: -len(suffix) - 1] for c in cols]
    table.index = (
        df["dataset"].str.replace("_", " ") + " (" + df["target"].str.replace("_", " ") + ")"
    )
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

    # Anchor the title to the table's top edge and crop to table + title only
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    cells = Bbox.union([c.get_window_extent(renderer) for c in tbl.get_celld().values()])
    center_x = ax.transAxes.inverted().transform((cells.x0 + cells.width / 2, cells.y1))
    heading = ax.annotate(
        title,
        xy=center_x,
        xycoords="axes fraction",
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=13,
        fontweight="bold",
    )
    fig.canvas.draw()
    crop = Bbox.union([cells, heading.get_window_extent(renderer)]).padded(8)
    fig.savefig(out_path, dpi=200, bbox_inches=crop.transformed(Affine2D().scale(1 / fig.dpi)))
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
