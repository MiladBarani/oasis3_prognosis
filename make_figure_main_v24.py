"""
Release v2.4 (2026-10-29) | this file last changed in v2.4
make_figure_main_v24.py: File 22/N  [v2.4b, standalone, no training]
==================================================================
One combined main figure of the audit (v2.4b), built from the same locked
result files and the same style as make_figures_v24.py:

  (a) rank inversion between sanity and faithfulness (bump chart)
  (b) structural zeros: observed vs all features, both designs, with the toy
      example in a text box
  (c) robustness of the inversion (forest plot), primary and landmark designs

It also writes the agreement matrix on its own (Supplement).

The main figure is laid out in inches on a fixed 6.5 x 8.0 in canvas (the text
width of the paper) and saved without a tight bounding box, so it is printed at
100% and the font sizes set here (at least 8 pt) are the printed sizes.

Output: results/figures/figMain_audit_v2.4.(png|pdf),
        results/figures/figS_agreement_matrix_v2.4.(png|pdf); never overwritten.
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from make_figures_v24 import (BLUE, ORANGE, INK, INK2, GRID, METHODS, LABEL, STYLE, FIG,
                              load, save, fmt, clean, rows_for)

FS = 8                       # minimum font size (pt) at print size
W_IN, H_IN = 6.5, 8.0        # canvas = text width of the paper
SHORTM = {"saliency": "Saliency", "smoothgrad": "SmoothGrad", "grad_input": "Grad×Input",
          "integrated_gradients": "Int. Gradients", "occlusion": "Occlusion"}
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 1, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS})


def axes_in(fig, left, bottom, width, height):
    """Axes placed in inches on the fixed canvas."""
    return fig.add_axes([left / W_IN, bottom / H_IN, width / W_IN, height / H_IN])


def text_in(fig, x, y, s, **kw):
    fig.text(x / W_IN, y / H_IN, s, **kw)


def save_fixed(fig, name):
    """Like make_figures_v24.save, but keeps the canvas size (no tight bounding box)."""
    os.makedirs(FIG, exist_ok=True)
    paths = [os.path.join(FIG, f"{name}_v2.4.{e}") for e in ("png", "pdf")]
    for p in paths:
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists; refusing to overwrite")
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    print("saved:", paths[0])


def panel_a(ax):
    sim = load("results/xai/sanity.json")["full_randomization_similarity"]
    pm = load("results/xai/faithfulness.json")["per_method"]
    S = {m: pm[m]["deletion_aopc"] + pm[m]["insertion_aopc"] + pm[m]["comprehensiveness"]
         - pm[m]["sufficiency"] for m in METHODS}
    r_san = {m: i + 1 for i, m in enumerate(sorted(METHODS, key=lambda m: sim[m]))}
    r_fai = {m: i + 1 for i, m in enumerate(sorted(METHODS, key=lambda m: -S[m]))}
    for m in METHODS:
        c, mk, ls = STYLE[m]
        ax.plot([0, 1], [r_san[m], r_fai[m]], color=c, lw=1.8, ls=ls, zorder=2)
        ax.scatter([0, 1], [r_san[m], r_fai[m]], s=34, color=c, marker=mk, edgecolor="white",
                   linewidth=1.2, zorder=3)
        ax.text(-0.1, r_san[m], f"{r_san[m]}. {SHORTM[m]}", ha="right", va="center", color=INK)
        ax.text(1.1, r_fai[m], f"{r_fai[m]}. {SHORTM[m]}", ha="left", va="center", color=INK)
    ax.text(0.05, 0.25, "Sanity rank", ha="right", va="bottom", color=INK2)
    ax.text(0.95, 0.25, "Faithfulness rank", ha="left", va="bottom", color=INK2)
    ax.set_xlim(-1.3, 2.3); ax.set_ylim(5.45, 0.0)
    ax.axis("off")


def panel_b(ax):
    prim = load("results/xai/structural_zero_effect.json")
    land = load("results_landmark/xai/structural_zero_effect.json")
    items = [("Agreement", lambda d: (d["agreement"]["observed"]["mean"], d["agreement"]["all"]["mean"]))]
    for m in METHODS:
        items.append((f"Sanity: {SHORTM[m]}",
                      (lambda mm: lambda d: (d["sanity_weight_randomization"][mm]["observed"],
                                             d["sanity_weight_randomization"][mm]["all"]))(m)))
    for i, (lab, get) in enumerate(items):
        for d, colour, off in ((prim, BLUE, -0.17), (land, ORANGE, 0.17)):
            o, al = get(d)
            y = i + off
            ax.plot([o, al], [y, y], color=colour, lw=1.5, zorder=2)
            ax.scatter([o], [y], s=24, facecolor="white", edgecolor=colour, linewidth=1.3, zorder=3)
            ax.scatter([al], [y], s=24, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items])
    ax.set_ylim(len(items) - 0.45, -0.55); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.05, 0.82); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Spearman correlation", color=INK, labelpad=2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); clean(ax)


def legend_and_toy(fig):
    ex = load("results/xai/structural_zero_example.json")["rho_by_number_of_shared_zeros"]
    h = [Line2D([], [], color=BLUE, lw=1.8, label="Primary"),
         Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=INK2, label="Observed only"),
         Line2D([], [], color=ORANGE, lw=1.8, label="Landmark"),
         Line2D([], [], ls="", marker="o", color=INK2, label="All 22 features")]
    fig.legend(handles=h, frameon=False, ncol=2, loc="upper left",
               bbox_to_anchor=(3.35 / W_IN, 5.0 / H_IN), handletextpad=0.4, columnspacing=1.0)
    toy = (f"Toy example: two unrelated rankings of 4 observed\n"
           f"features give ρ = {ex['0']:.2f}; adding 2 or 3 never-observed\n"
           f"features scored 0 by both gives ρ = {ex['2']:.2f} or {ex['3']:.2f}.")
    text_in(fig, 3.4, 4.2, toy, ha="left", va="bottom", color=INK, fontsize=FS,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f4f4f2", ec=GRID))


SHORT_ROWS = ["Representative model", "Bootstrap, 95% interval", "20 models, mean, range",
              "Del-AOPC only", "Ins-AOPC only", "Comprehensiveness only", "−Sufficiency only", "Del + Ins",
              "Compr − Suff", "Mean of the four ranks"]


def panel_c(ax_p, ax_l, fig):
    prim, land = rows_for("results"), rows_for("results_landmark")
    assert len(prim) == len(SHORT_ROWS) == len(land)
    sd_bs = load("results_v2.1_backup/xai/triax_bootstrap.json")
    sd_ag = load("results_v2.1_backup/xai/triax_multiseed.json")["aggregate"]
    B = sd_bs["B"]; p = sd_bs["bootstrap"]
    same_day = [("Same-day: bootstrap", p["rho_median"], p["rho_ci95"][0], p["rho_ci95"][1],
                 f"{round(p['p_rho_negative'] * B)}/{B}"),
                ("Same-day: 20 models", sd_ag["rho_mean"], sd_ag["rho_min"], sd_ag["rho_max"],
                 f"{round(sd_ag['frac_rho_negative'] * 20)}/20")]
    labels = SHORT_ROWS + [r[0] for r in same_day]
    n = len(labels)
    for ax, rows, colour, title in ((ax_p, list(prim) + same_day, BLUE, "Primary design (N = 994)"),
                                    (ax_l, list(land), ORANGE, "Landmark design (N = 807)")):
        ax.axvline(0, color=INK2, lw=1)
        for i, (_, x, lo, hi, cnt) in enumerate(rows):
            if lo is not None:
                ax.plot([lo, hi], [i, i], color=colour, lw=1.8, solid_capstyle="round")
            ax.scatter([x], [i], s=30 if i > 2 else 42, color=colour, edgecolor="white", linewidth=1,
                       marker="D" if i == 0 else "o", zorder=3)
            if cnt:
                ax.text(1.04, i, cnt, transform=ax.get_yaxis_transform(), ha="left", va="center",
                        color=INK2, clip_on=False)
        ax.text(1.04, -1.1, "ρ < 0", transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=INK2, clip_on=False)
        ax.axhline(2.5, color=GRID, lw=0.8)
        if colour == BLUE:
            ax.axhline(9.5, color=GRID, lw=0.8)
        ax.set_xlim(-1.0, 0.6); ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks([-1.0, -0.5, 0, 0.5])
        ax.set_xlabel(r"$\rho(\pi_{\mathrm{san}}, \pi_{\mathrm{faith}})$", color=INK, labelpad=2)
        ax.set_title(title, loc="left", color=INK, fontsize=FS, pad=10)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        clean(ax)
    ax_p.set_yticks(range(n)); ax_p.set_yticklabels(labels); ax_p.tick_params(axis="y", length=0)
    ax_l.set_yticks(range(n)); ax_l.set_yticklabels([]); ax_l.tick_params(axis="y", length=0)


def main_figure():
    rho = load("results/xai/triax_bootstrap.json")["point"]["rho"]
    fig = plt.figure(figsize=(W_IN, H_IN))
    # (a) top left
    text_in(fig, 0.0, 7.88, f"(a) Rank inversion (ρ = {fmt(rho, 2)})",
            ha="left", va="top", color=INK, fontsize=FS + 1)
    panel_a(axes_in(fig, 0.0, 5.25, 3.05, 2.35))
    # (b) top right
    text_in(fig, 3.35, 7.88, "(b) Structural zeros: observed vs all features",
            ha="left", va="top", color=INK, fontsize=FS + 1)
    panel_b(axes_in(fig, 4.35, 5.55, 2.1, 2.05))
    legend_and_toy(fig)
    # (c) bottom, full width
    text_in(fig, 0.0, 3.95, "(c) Robustness of the inversion (rows below the first line: "
            "alternative faithfulness scores)", ha="left", va="top", color=INK, fontsize=FS + 1)
    ax_p = axes_in(fig, 1.75, 0.42, 1.6, 3.0)
    ax_l = axes_in(fig, 4.1, 0.42, 1.6, 3.0)
    panel_c(ax_p, ax_l, fig)
    save_fixed(fig, "figMain_audit")


def agreement_matrix():
    with open("results/xai/agreement_matrix.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    mat = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    im = ax.imshow(mat, cmap=cmap, vmin=0.4, vmax=1.0)
    lab = [LABEL[n] for n in names]
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, rotation=35, ha="right")
    ax.set_yticks(range(5)); ax.set_yticklabels(lab)
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            ax.text(j, i, f"{v:.3f}" if (i != j and v >= 0.995) else f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.75 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "figS_agreement_matrix")


if __name__ == "__main__":
    which = sys.argv[1:] or ["main", "agreement"]
    for w in which:
        {"main": main_figure, "agreement": agreement_matrix}[w]()
