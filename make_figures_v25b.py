"""
Release v2.5 (2026-11-05) | this file last changed in v2.5b
make_figures_v25b.py: File 25/N  [v2.5b, standalone, no training]
==================================================================
Single-column cohort-selection figure (CONSORT-style) of the HISS version.

HISS sizes single-column figures at 84 mm (3.31 in). The Springer Nature
template with [iicol] has a column width of 216.24 pt (2.99 in), so the
figure is printed there at 90.5% of its size. All fonts are set to 9 pt:
9 pt at 84 mm and 8.1 pt in the template column.

The counts are computed exactly as in make_figures_v25.consort (same data
module, same rules, same split): total, eligible, excluded by reason, train
and test. Only the layout changes: the boxes are stacked vertically, and the
title is left to the caption. Nothing is trained.

Output: results/figures/fig_consort_v2.5b.(png|pdf); never overwritten.
Usage:  python make_figures_v25b.py [data/integrated_data_rebuilt.csv]
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_figures_v24 import FIG

FS = 9.0                 # 9 pt at 84 mm -> 8.1 pt at the 2.99 in template column
WIDTH_IN = 84 / 25.4     # HISS single-column width
HEIGHT_IN = 3.55


def save_v25b(fig, name):
    """Fixed canvas (no tight bounding box); refuses to overwrite."""
    os.makedirs(FIG, exist_ok=True)
    paths = [os.path.join(FIG, f"{name}_v2.5b.{e}") for e in ("png", "pdf")]
    for p in paths:
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists; refusing to overwrite")
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    print("saved:", paths[0])


def cohort_counts(csv):
    """Same counting rules as make_figures_v25.consort."""
    from oasis_prognosis_data import (load_raw, _label_and_window, patient_level_split,
                                      build_prognosis_dataset, MIN_INPUT_VISITS, ID_COL,
                                      LABEL_COL, DEMENTIA_LABEL)
    df = load_raw(csv)
    total = df[ID_COL].nunique()
    n_short = n_dem = n_other = n_final = 0
    for _, pdf in df.groupby(ID_COL):
        pdf = pdf.reset_index(drop=True)
        if len(pdf) < MIN_INPUT_VISITS:
            n_short += 1
            continue
        if _label_and_window(pdf) is None:
            lab0 = pdf[LABEL_COL].values[0]
            if not np.isnan(lab0) and lab0 >= DEMENTIA_LABEL:
                n_dem += 1
            else:
                n_other += 1
            continue
        n_final += 1
    ds = build_prognosis_dataset(csv, verbose=False)
    tr, te = patient_level_split(ds, 0.3, 42)
    return dict(total=total, eligible=n_final, train=len(tr), test=len(te), demented=n_dem,
                short=n_short, other=n_other, min_visits=MIN_INPUT_VISITS)


def consort_single_column(csv):
    c = cohort_counts(csv)
    print(f"  counts: total {c['total']}, eligible {c['eligible']}, train {c['train']}, test {c['test']}, "
          f"excluded {c['total'] - c['eligible']} (demented {c['demented']}, short {c['short']}, "
          f"other {c['other']})")

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, WIDTH_IN); ax.set_ylim(0, HEIGHT_IN)   # data units = inches
    edge = "#34495e"

    def box(x, y, bw, bh, text, fc="#eef2f7", ha="center"):
        ax.add_patch(plt.Rectangle((x, y), bw, bh, fc=fc, ec=edge, lw=1.0))
        tx = x + bw / 2 if ha == "center" else x + 0.08
        ax.text(tx, y + bh / 2, text, ha=ha, va="center", fontsize=FS, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=edge, lw=1.0, shrinkA=0, shrinkB=0))

    x_main = 0.55                                             # vertical flow line
    box(0.08, 2.98, 2.10, 0.50, f"OASIS-3 participants\nN = {c['total']}")
    box(0.85, 1.95, 2.37, 0.86,
        f"Excluded (N = {c['total'] - c['eligible']}):\n"
        f"• demented at baseline: {c['demented']}\n"
        f"• < {c['min_visits']} visits: {c['short']}\n"
        f"• short window / follow-up: {c['other']}",
        fc="#fbf6e7", ha="left")
    ax.plot([x_main, x_main], [2.98, 2.38], color=edge, lw=1.0)
    arrow(x_main, 2.38, 0.85, 2.38)
    arrow(x_main, 2.38, x_main, 1.70)
    box(0.08, 1.20, 2.10, 0.50, f"Eligible for prognosis\nN = {c['eligible']}")
    arrow(1.13, 1.20, 0.80, 0.62)
    arrow(1.13, 1.20, 2.35, 0.62)
    box(0.08, 0.10, 1.45, 0.52, f"Train\nN = {c['train']}", fc="#dce8f5")
    box(1.70, 0.10, 1.45, 0.52, f"Test\nN = {c['test']}", fc="#f5e3dc")
    save_v25b(fig, "fig_consort")


if __name__ == "__main__":
    args = sys.argv[1:]
    csv = next((a for a in args if a.endswith(".csv")), "data/integrated_data_rebuilt.csv")
    consort_single_column(csv)
