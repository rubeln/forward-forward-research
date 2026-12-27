#!/usr/bin/env python3
"""
make_summary_tables.py - LaTeX / Markdown tables straight from the exported summary (no training, no raw result files)
=====================================================================================================================
Reads ONLY ``plots/summary/summary.csv`` (written by ``export_summary.py``).  Columns are looked up by name and the
winner of every row is computed from the very numbers that are printed, so a transposed column or a hand-bolded
winner cannot happen.  Methods and targets keep the order stored in the file (``method_order`` / ``target_order``).

Tables written to ``<out>/tables/`` (``.tex`` and ``.md`` each):

    <metric>_mean_std      mean +- std over the seeds       (metric: nRMSE, nMAE, MSE)   winner = lowest mean
    <metric>_median_iqr    median [IQR] over the seeds                                    winner = lowest median
    ratio_<ref>            per-target mean-MSE ratio to the reference method (+ geometric mean over targets)
    budget                 median over targets of train GFLOPs, inference kFLOPs / sample, update count,
                           peak heap MiB, state KiB and nRMSE-mean, with ratios to the reference method

A winner is bold; ties after rounding are all bold.  Only targets for which *every* shown method has data enter the
"Mean" rows and the geometric means, and the number of such targets is printed.

Usage:
    python3 plots/make_summary_tables.py
    python3 plots/make_summary_tables.py --methods FF-RGL,FF-RGL-NoResidual,FF-RGL-NoSkip --ref FF-RGL --tag bridge
    python3 plots/make_summary_tables.py --methods Adam-Base,Adam-Base-MB32 --ref Adam-Base --tag adam_batch
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREC = {"nRMSE": 3, "nMAE": 3, "MSE": 3}
BUDGET_COLS = [
    ("train_GFLOPs", "Train GFLOPs", 2),
    ("inference_kFLOPs_per_sample", "Inference kFLOPs/sample", 2),
    ("update_count", "Updates", 0),
    ("peak_heap_MiB", "Peak heap MiB", 3),
    ("state_KiB", "State KiB", 1),
]


def load(path: Path, methods: list | None):
    df = pd.read_csv(path)
    order = df.drop_duplicates("method").sort_values("method_order")["method"].tolist()
    if methods:
        missing = [m for m in methods if m not in order]
        if missing:
            raise SystemExit(f"methods not in {path.name}: {missing}  (available: {order})")
        order = [m for m in order if m in methods]
        df = df[df.method.isin(order)]
    targets = df.drop_duplicates("target").sort_values("target_order")[["target", "target_label"]].values.tolist()
    return df, order, targets


def cell_lookup(df: pd.DataFrame, method: str, target: str, col: str):
    r = df[(df.method == method) & (df.target == target)]
    if r.empty:
        return float("nan")
    return float(r.iloc[0][col])


def winners(values: list, prec: int, lower_is_better: bool = True) -> list:
    """Mark the best entries (NaN never wins); comparison on the rounded printed values."""
    r = [round(v, prec) if not math.isnan(v) else float("nan") for v in values]
    ok = [v for v in r if not math.isnan(v)]
    if not ok:
        return [False] * len(values)
    best = min(ok) if lower_is_better else max(ok)
    return [(not math.isnan(v)) and v == best for v in r]


def fmt(v: float, prec: int) -> str:
    return "--" if math.isnan(v) else f"{v:.{prec}f}"


def bold(text: str, on: bool, tex: bool) -> str:
    if not on:
        return text
    return f"\\textbf{{{text}}}" if tex else f"**{text}**"


class Table:
    def __init__(self, header: list, align: str):
        self.header, self.align, self.rows, self.rules = header, align, [], set()

    def add(self, cells: list, rule_before: bool = False):
        if rule_before:
            self.rules.add(len(self.rows))
        self.rows.append(cells)

    def tex(self, caption: str = "") -> str:
        def esc(s):
            return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")

        out = [f"% {caption}", f"\\begin{{tabular}}{{{self.align}}}", "\\toprule"]
        out.append(" & ".join(esc(h) for h in self.header) + " \\\\")
        out.append("\\midrule")
        for i, r in enumerate(self.rows):
            if i in self.rules:
                out.append("\\midrule")
            first, rest = r[0], r[1:]
            out.append(" & ".join([esc(first)] + rest) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(out) + "\n"

    def md(self, caption: str = "") -> str:
        out = [f"<!-- {caption} -->", "| " + " | ".join(self.header) + " |"]
        out.append("|" + "|".join([":--"] + ["--:"] * (len(self.header) - 1)) + "|")
        for r in self.rows:
            out.append("| " + " | ".join(r) + " |")
        return "\n".join(out) + "\n"


def stat_table(df, methods, targets, metric: str, centre: str, spread: str, tex: bool):
    """Rows = targets, columns = methods; ``centre`` +- (or [..]) ``spread``; winner = lowest centre."""
    prec = PREC[metric]
    t = Table(["Target"] + methods, "l" + "r" * len(methods))
    full = [
        tag
        for tag, _ in targets
        if all(not math.isnan(cell_lookup(df, m, tag, f"{metric}_{centre}")) for m in methods)
    ]
    for tag, label in targets:
        cen = [cell_lookup(df, m, tag, f"{metric}_{centre}") for m in methods]
        spr = [cell_lookup(df, m, tag, f"{metric}_{spread}") for m in methods]
        marks = winners(cen, prec)
        cells = []
        for c, s, mk in zip(cen, spr, marks, strict=False):
            if math.isnan(c):
                cells.append("--")
            elif centre == "mean":
                cells.append(bold(f"{c:.{prec}f} " + ("$\\pm$" if tex else "±") + f" {s:.{prec}f}", mk, tex))
            else:
                cells.append(bold(f"{c:.{prec}f} [{s:.{prec}f}]", mk, tex))
        t.add([label] + cells)
    if full:
        means = [float(np.mean([cell_lookup(df, m, tag, f"{metric}_{centre}") for tag in full])) for m in methods]
        marks = winners(means, prec)
        t.add([f"{centre.capitalize()} ({len(full)} targets)"] + [bold(fmt(v, prec), mk, tex) for v, mk in zip(means, marks, strict=False)], True)
    return t, len(full)


def ratio_table(df, methods, targets, ref: str, tex: bool):
    """Per-target mean MSE of each method divided by the reference's (< 1: better than the reference)."""
    t = Table(["Target"] + methods, "l" + "r" * len(methods))
    per = {m: [] for m in methods}
    for tag, label in targets:
        base = cell_lookup(df, ref, tag, "MSE_mean")
        vals = [cell_lookup(df, m, tag, "MSE_mean") / base for m in methods]
        marks = winners(vals, 2)
        t.add([label] + [bold(fmt(v, 2), mk, tex) for v, mk in zip(vals, marks, strict=False)])
        for m, v in zip(methods, vals, strict=False):
            per[m].append(v)
    ok = [i for i in range(len(targets)) if all(not math.isnan(per[m][i]) and per[m][i] > 0 for m in methods)]
    if ok:
        g = [math.exp(sum(math.log(per[m][i]) for i in ok) / len(ok)) for m in methods]
        marks = winners(g, 2)
        t.add([f"Geo. mean ({len(ok)} targets)"] + [bold(fmt(v, 2), mk, tex) for v, mk in zip(g, marks, strict=False)], True)
        wins = [sum(per[m][i] < 1 for i in ok) for m in methods]
        t.add(["Targets better than ref."] + [str(w) for w in wins])
    return t


def budget_table(df, methods, targets, ref: str, tex: bool):
    """One row per method: median over the targets that have budget data of every metric, ratio to the reference."""
    cols = [("nRMSE_mean", "nRMSE (seed mean)", 3)] + BUDGET_COLS
    t = Table(["Method"] + [c[1] for c in cols] + ["Train x ref", "Inference x ref"], "l" + "r" * (len(cols) + 2))
    med = {}
    for m in methods:
        sub = df[df.method == m]
        med[m] = {c: float(sub[c].astype(float).median()) if c in sub and sub[c].notna().any() else float("nan") for c, _, _ in cols}
    for m in methods:
        cells = [m]
        for c, _, p in cols:
            marks = winners([med[x][c] for x in methods], p)
            cells.append(bold(fmt(med[m][c], p), marks[methods.index(m)], tex))
        r_tr = med[m]["train_GFLOPs"] / med[ref]["train_GFLOPs"] if ref in med else float("nan")
        r_in = med[m]["inference_kFLOPs_per_sample"] / med[ref]["inference_kFLOPs_per_sample"] if ref in med else float("nan")
        cells += [fmt(r_tr, 2), fmt(r_in, 2)]
        t.add(cells)
    return t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=HERE / "summary" / "summary.csv")
    ap.add_argument("--out", type=Path, default=HERE / "summary" / "tables")
    ap.add_argument("--methods", default=None, help="comma-separated subset (default: every method in the file)")
    ap.add_argument("--ref", default=None, help="reference method of the ratio / budget tables (default: first method)")
    ap.add_argument("--tag", default="all", help="name prefix of the written files")
    args = ap.parse_args()

    methods_arg = [m.strip() for m in args.methods.split(",")] if args.methods else None
    df, methods, targets = load(args.summary, methods_arg)
    ref = args.ref or methods[0]
    if ref not in methods:
        raise SystemExit(f"--ref {ref!r} is not among the shown methods {methods}")
    args.out.mkdir(parents=True, exist_ok=True)

    written = []
    for metric in ("nRMSE", "nMAE", "MSE"):
        for centre, spread, name in (("mean", "std", "mean_std"), ("median", "iqr", "median_iqr")):
            tt, n = stat_table(df, methods, targets, metric, centre, spread, True)
            tm, _ = stat_table(df, methods, targets, metric, centre, spread, False)
            cap = (
                f"{metric}: mean +- std over seeds"
                if centre == "mean"
                else f"{metric}: median [IQR] over seeds"
            ) + "; lower is better, best value bold"
            (args.out / f"{args.tag}_{metric}_{name}.tex").write_text(tt.tex(cap), encoding="utf-8")
            (args.out / f"{args.tag}_{metric}_{name}.md").write_text(tm.md(cap), encoding="utf-8")
            written.append(f"{args.tag}_{metric}_{name}")
            print(f"{metric:6s} {centre:6s}: {n} targets with data for all {len(methods)} methods")
    for ext, tex in (("tex", True), ("md", False)):
        rt = ratio_table(df, methods, targets, ref, tex)
        bt = budget_table(df, methods, targets, ref, tex)
        render = (lambda t, c: t.tex(c)) if tex else (lambda t, c: t.md(c))
        (args.out / f"{args.tag}_ratio_{ref}.{ext}").write_text(
            render(rt, f"mean MSE / mean MSE of {ref}"), encoding="utf-8"
        )
        (args.out / f"{args.tag}_budget.{ext}").write_text(render(bt, "median over targets"), encoding="utf-8")
    written += [f"{args.tag}_ratio_{ref}", f"{args.tag}_budget"]
    print(f"\nreference: {ref}\nmethods : {methods}\nwrote {len(written)} tables (.tex + .md) to {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
