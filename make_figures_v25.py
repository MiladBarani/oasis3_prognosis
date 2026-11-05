"""
Release v2.5 (2026-11-05) | this file last changed in v2.5
make_figures_v25.py: File 24/N  [v2.5, standalone, no training]
==================================================================
Main figures of the HISS version (v2.5). The Springer Nature template with
[iicol] has a text width of 455.24 pt (6.30 in), so full-width figures are
printed at 6.30 in.

  main      combined audit figure: same layout as make_figures_v24c.py, with
            the font size raised from 8 to 8.3 pt, so it prints at >= 8 pt when
            the 6.5 in canvas is scaled to 6.30 in
  landmark  landmark design timeline: same as make_figures_v24c.py, fonts 8.3 pt
  consort   cohort selection (CONSORT-style): same counts and layout as
            make_figures_extended.s1_consort (v2.2), drawn on a 6.30 in canvas so
            every font is printed at its set size (>= 8.5 pt)

Every value is read from the same sources as before (locked JSON files; the
cohort counts from the read-only data module). Nothing is trained.

Output: results/figures/<name>_v2.5.(png|pdf); never overwritten.
Usage:  python make_figures_v25.py [main] [landmark] [consort] [data/integrated_data_rebuilt.csv]
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import make_figure_main_v24 as m24
import make_figures_v24c as m24c
from make_figures_v24 import FIG

FS_V25 = 8.3        # 8.3 pt on the 6.5 in canvas -> 8.04 pt at 6.30 in
TEXT_WIDTH_IN = 455.24 / 72.27


def save_v25(fig, name):
    """Fixed canvas (no tight bounding box); refuses to overwrite."""
    os.makedirs(FIG, exist_ok=True)
    paths = [os.path.join(FIG, f"{name}_v2.5.{e}") for e in ("png", "pdf")]
    for p in paths:
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists; refusing to overwrite")
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    print("saved:", paths[0])


def use_font_v25():
    m24.FS = m24c.FS = FS_V25
    plt.rcParams.update({"font.size": FS_V25, "axes.titlesize": FS_V25 + 1, "axes.labelsize": FS_V25,
                         "xtick.labelsize": FS_V25, "ytick.labelsize": FS_V25, "legend.fontsize": FS_V25})
    m24c.save_fixed = save_v25


def main_figure():
    use_font_v25()
    m24c.main_figure()


def landmark_timeline():
    use_font_v25()
    m24c.landmark_timeline()


def consort(csv):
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
    ntr, nte = len(tr), len(te)
    print(f"  counts: total {total}, eligible {n_final}, train {ntr}, test {nte}, "
          f"excluded {total - n_final} (demented {n_dem}, short {n_short}, other {n_other})")

    w = TEXT_WIDTH_IN
    fig, ax = plt.subplots(figsize=(w, w * 5.2 / 7.6))
    ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(2.8, 9.4)

    def box(x, y, bw, bh, text, fc="#eef2f7", fs=10):
        ax.add_patch(plt.Rectangle((x, y), bw, bh, fc=fc, ec="#34495e", lw=1.2))
        ax.text(x + bw / 2, y + bh / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#34495e", lw=1.3))

    box(1.4, 8.0, 4.4, 1.1, f"OASIS-3 participants\nN = {total}")
    arrow(3.6, 8.0, 3.6, 7.1)
    box(1.4, 6.0, 4.4, 1.1, f"Eligible for prognosis\nN = {n_final}")
    ax.plot([3.6, 6.2], [7.55, 7.55], color="#34495e", lw=1.1)
    arrow(6.2, 7.55, 6.4, 7.55)
    box(6.4, 6.8, 3.4, 1.5,
        f"Excluded (N = {total - n_final}):\n"
        f"• demented at baseline: {n_dem}\n"
        f"• < {MIN_INPUT_VISITS} visits: {n_short}\n"
        f"• short window / follow-up: {n_other}",
        fc="#fbf6e7", fs=8.5)
    arrow(3.6, 6.0, 2.2, 5.0)
    arrow(3.6, 6.0, 5.0, 5.0)
    box(0.4, 3.8, 3.6, 1.1, f"Train\nN = {ntr}", fc="#dce8f5")
    box(4.2, 3.8, 3.6, 1.1, f"Test\nN = {nte}", fc="#f5e3dc")
    ax.set_title("Cohort selection (CONSORT-style)", fontsize=11, y=0.98)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01)
    save_v25(fig, "fig_consort")


if __name__ == "__main__":
    args = sys.argv[1:]
    csv = next((a for a in args if a.endswith(".csv")), "data/integrated_data_rebuilt.csv")
    which = [a for a in args if not a.endswith(".csv")] or ["main", "landmark", "consort"]
    for w in which:
        {"main": main_figure, "landmark": landmark_timeline, "consort": lambda: consort(csv)}[w]()
