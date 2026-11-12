"""
Release v2.6 (2026-11-12) | this file last changed in v2.6
make_figures_v26.py: File 26/N  [v2.6, standalone, no training]
==================================================================
Figures of the v2.6 paper (HISS) that move from the Supplement into the main
text, and the two Supplement panels that stay behind:

  figMain_roc_calibration  main text, full width (6.30 in): (a) ROC curve and
                           (b) reliability curve of the representative GRU-D
  figMain_agreement        main text, one column (3.00 in): cross-method
                           agreement matrix of the five attribution methods
  figS_pr                  Supplement (4.0 in): precision-recall curve
  figS_dca                 Supplement (4.0 in): decision curve

Why a new script: the old outputs (make_figures.py fig2_roc_pr,
clinical_metrics.py Fig_3_calibration_dca, make_figure_main_v24.py
figS_agreement_matrix) print at 5 to 7 pt at these widths. Here every figure is
drawn on a fixed canvas of its printed size and saved without a tight bounding
box, so the font sizes set below (at least 8 pt) are the printed sizes.

Inputs (locked files, nothing is trained or re-predicted):
  results/artifacts/test_probs.npz     (y_test, GRU_D probabilities; written by
                                        confusion_consistent.py)
  results/xai/agreement_matrix.csv     (written by xai_grud.py)
  results/clinical_metrics.json        (ECE and calibration offset, for the check)

Checks (the script stops if one fails): ROC-AUC 0.922, PR-AUC 0.667,
ECE 0.110 and mean predicted minus observed +0.045, as reported in the paper;
every text element >= 8 pt; no em-dash in any text.
The reliability bins and the ECE use clinical_metrics.reliability (10 equal-width
bins); the decision curve uses the same grid and formulas as
make_figures_extended.s4_dca.

Output: results/figures/<name>_v2.6.(png|pdf); never overwritten.
Usage:  python make_figures_v26.py
"""

from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from clinical_metrics import reliability
from make_figures_v24 import BLUE, INK, INK2, GRID, FIG

sys.stdout.reconfigure(encoding="utf-8")

FS = 8                      # minimum font size (pt) at print size
FULL_W = 6.30               # text width of the template [iicol] (455.24 pt)
COL_W = 3.00                # column width of the template [iicol] (216.24 pt)
SUPP_W = 4.00               # Supplement figures, included at width=4in
SHORT = {"saliency": "Saliency", "smoothgrad": "SmoothGrad", "grad_input": "Grad×Input",
         "integrated_gradients": "Int. Gradients", "occlusion": "Occlusion"}
REF = "#8a8986"             # reference lines (chance, perfect calibration, treat all)

plt.rcParams.update({
    "font.size": FS, "axes.titlesize": FS + 1, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
})


# ---------------------------------------------------------------- helpers
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    def ax_in(left, bottom, width, height):
        return fig.add_axes([left / w, bottom / h, width / w, height / h])
    return fig, ax_in


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)
    for s in ax.spines.values():
        s.set_linewidth(0.6)


def check_text(fig, name):
    """Every visible text >= FS pt and free of em-dashes."""
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s or not t.get_visible():
            continue
        if t.get_fontsize() < FS - 1e-9:
            raise SystemExit(f"{name}: text {s!r} is {t.get_fontsize()} pt (< {FS} pt)")
        if "—" in s:
            raise SystemExit(f"{name}: text {s!r} contains an em-dash")


def save(fig, name):
    """Fixed canvas (no tight bounding box); refuses to overwrite."""
    check_text(fig, name)
    os.makedirs(FIG, exist_ok=True)
    paths = [os.path.join(FIG, f"{name}_v2.6.{e}") for e in ("png", "pdf")]
    for p in paths:
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists; refusing to overwrite")
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1], metadata={"CreationDate": None})   # byte-reproducible PDF
    plt.close(fig)
    print("saved:", paths[0], "and .pdf")


def expect(label, value, text):
    if value != text:
        raise SystemExit(f"check failed: {label} = {value}, expected {text}")
    print(f"check ok: {label} = {value}")


# ---------------------------------------------------------------- data
def load_probs():
    d = np.load(os.path.join("results", "artifacts", "test_probs.npz"), allow_pickle=True)
    return d["y_test"].astype(int), d["GRU_D"].astype(float)


def run_checks(y, p):
    auc = roc_auc_score(y, p)
    ap = average_precision_score(y, p)
    ece, xs, ys, ns = reliability(y, p)
    offset = float(p.mean() - y.mean())
    with open(os.path.join("results", "clinical_metrics.json"), encoding="utf-8") as f:
        locked = json.load(f)["calibration"]["GRU-D"]
    expect("ROC-AUC", f"{auc:.3f}", "0.922")
    expect("PR-AUC", f"{ap:.3f}", "0.667")
    expect("ECE", f"{ece:.3f}", "0.110")
    expect("mean predicted - observed", f"{offset:+.3f}", "+0.045")
    expect("ECE vs clinical_metrics.json", f"{ece:.6f}", f"{locked['ece']:.6f}")
    expect("offset vs clinical_metrics.json", f"{offset:.6f}",
           f"{locked['mean_pred_minus_obs']:.6f}")
    return dict(auc=auc, ap=ap, ece=ece, offset=offset, bins=(xs, ys, ns))


# ---------------------------------------------------------------- figures
def fig_roc_calibration(y, p, m):
    W, H = FULL_W, 2.75
    fig, ax_in = canvas(W, H)
    a = ax_in(0.55, 0.47, 2.45, 1.95)
    b = ax_in(3.70, 0.47, 2.45, 1.95)

    fpr, tpr, _ = roc_curve(y, p)
    a.plot([0, 1], [0, 1], ls="--", color=REF, lw=1, label="Chance")
    a.plot(fpr, tpr, color=BLUE, lw=1.6, label=f"GRU-D, AUC = {m['auc']:.3f}")
    a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
    a.legend(frameon=False, loc="lower right", handlelength=1.8)

    xs, ys, _ = m["bins"]
    b.plot([0, 1], [0, 1], ls="--", color=REF, lw=1, label="Perfect calibration")
    b.plot(xs, ys, "o-", color=BLUE, lw=1.6, ms=4, label="GRU-D")
    b.text(0.04, 0.96, f"ECE = {m['ece']:.3f}\nmean predicted − observed\n= {m['offset']:+.3f}",
           transform=b.transAxes, ha="left", va="top", fontsize=FS, color=INK)
    b.set_xlabel("Predicted probability"); b.set_ylabel("Observed frequency")
    b.legend(frameon=False, loc="lower right", handlelength=1.8)

    for ax, title in ((a, "(a) ROC curve"), (b, "(b) Reliability curve")):
        style_axes(ax)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(title, loc="left", fontsize=FS + 1, pad=6)
    save(fig, "figMain_roc_calibration")


def fig_agreement():
    with open(os.path.join("results", "xai", "agreement_matrix.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    mat = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    W, H = COL_W, 2.48
    fig, ax_in = canvas(W, H)
    ax = ax_in(0.84, 0.62, 1.78, 1.80)
    cax = ax_in(2.68, 0.62, 0.08, 1.80)
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    im = ax.imshow(mat, cmap=cmap, vmin=0.4, vmax=1.0, aspect="auto")
    lab = [SHORT[n] for n in names]
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, rotation=40, ha="right",
                                                rotation_mode="anchor")
    ax.set_yticks(range(5)); ax.set_yticklabels(lab)
    ax.tick_params(length=0, pad=2)
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            ax.text(j, i, f"{v:.3f}" if (i != j and v >= 0.995) else f"{v:.2f}",
                    ha="center", va="center", fontsize=FS,
                    color="white" if v > 0.75 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(length=2, width=0.6, labelsize=FS)
    save(fig, "figMain_agreement")


def fig_pr(y, p, m):
    W, H = SUPP_W, 2.9
    fig, ax_in = canvas(W, H)
    ax = ax_in(0.60, 0.48, 3.25, 2.30)
    pre, rec, _ = precision_recall_curve(y, p)
    ax.plot(rec, pre, color=BLUE, lw=1.6, label=f"GRU-D, PR-AUC = {m['ap']:.3f}")
    ax.axhline(y.mean(), ls="--", color=REF, lw=1,
               label=f"Baseline (prevalence) = {y.mean():.2f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=False, loc="upper right", handlelength=1.8)
    style_axes(ax)
    save(fig, "figS_pr")


def fig_dca(y, p):
    n, prev = len(y), y.mean()
    pts = np.linspace(0.01, 0.6, 80)            # same grid as make_figures_extended.s4_dca
    nb_model, nb_all = [], []
    for pt in pts:
        pred = (p >= pt).astype(int)
        tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0))
        nb_model.append(tp / n - fp / n * (pt / (1 - pt)))
        nb_all.append(prev - (1 - prev) * (pt / (1 - pt)))
    W, H = SUPP_W, 2.9
    fig, ax_in = canvas(W, H)
    ax = ax_in(0.68, 0.48, 3.17, 2.30)
    ax.plot(pts, nb_model, color=BLUE, lw=1.6, label="GRU-D model")
    ax.plot(pts, nb_all, color=REF, lw=1, ls="--", label="Treat all")
    ax.axhline(0, color=INK2, lw=1, label="Treat none")
    ax.set_ylim(min(-0.05, min(nb_model) - 0.02), prev + 0.03)
    ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    ax.legend(frameon=False, loc="upper right", handlelength=1.8)
    style_axes(ax)
    save(fig, "figS_dca")


if __name__ == "__main__":
    y, p = load_probs()
    m = run_checks(y, p)
    fig_roc_calibration(y, p, m)
    fig_agreement()
    fig_pr(y, p, m)
    fig_dca(y, p)
