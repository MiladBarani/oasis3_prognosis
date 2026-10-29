"""
Release v2.4 (2026-10-29) | this file last changed in v2.4c
make_figures_v24c.py: File 23/N  [v2.4c, standalone, no training]
==================================================================
Two redrawn figures of the v2.4c paper. They reuse the loaders, palette and
panel functions of make_figures_v24.py and make_figure_main_v24.py, so every
value is read from the same locked result files; nothing is trained.

  main      combined audit figure, compact layout: the legend and the toy
            example of panel (b) sit under panel (a), with a colour key for (a)
  landmark  landmark design timeline (same content as V4 of make_figures_v24.py),
            drawn at the text width with every font at least 8 pt

Both figures are laid out on a fixed canvas 6.5 in wide (the text width of the
paper) and saved without a tight bounding box, so they print at 100% and the
font sizes set here are the printed sizes.

Output: results/figures/figMain_audit_v2.4c.(png|pdf),
        results/figures/fig_landmark_timeline_v2.4c.(png|pdf); never overwritten.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from make_figures_v24 import BLUE, ORANGE, AQUA, INK, INK2, GRID, FIG, load, fmt
from make_figure_main_v24 import FS, panel_a, panel_b, panel_c

W_IN = 6.5                   # canvas width = text width of the paper


def axes_in(fig, h_in, left, bottom, width, height):
    """Axes placed in inches on a fixed canvas of height h_in."""
    return fig.add_axes([left / W_IN, bottom / h_in, width / W_IN, height / h_in])


def text_in(fig, h_in, x, y, s, **kw):
    fig.text(x / W_IN, y / h_in, s, **kw)


def save_fixed(fig, name):
    """Keeps the canvas size (no tight bounding box); refuses to overwrite."""
    os.makedirs(FIG, exist_ok=True)
    paths = [os.path.join(FIG, f"{name}_v2.4c.{e}") for e in ("png", "pdf")]
    for p in paths:
        if os.path.exists(p):
            raise SystemExit(f"{p} already exists; refusing to overwrite")
    fig.savefig(paths[0], dpi=300)
    fig.savefig(paths[1])
    plt.close(fig)
    print("saved:", paths[0])


# ── main: compact combined audit figure ────────────────────────────
def main_figure():
    H = 7.4
    rho = load("results/xai/triax_bootstrap.json")["point"]["rho"]
    ex = load("results/xai/structural_zero_example.json")["rho_by_number_of_shared_zeros"]
    fig = plt.figure(figsize=(W_IN, H))
    title = dict(ha="left", va="top", color=INK, fontsize=FS + 1)

    # (a) top left, with its colour key underneath
    text_in(fig, H, 0.0, 7.32, f"(a) Rank inversion (ρ = {fmt(rho, 2)})", **title)
    panel_a(axes_in(fig, H, 0.0, 5.05, 3.05, 2.0))
    key_a = [Line2D([], [], color=BLUE, lw=1.8, label="Pure gradient"),
             Line2D([], [], color=ORANGE, lw=1.8, label="Input-weighted"),
             Line2D([], [], color=AQUA, lw=1.8, label="Occlusion")]
    fig.legend(handles=key_a, frameon=False, ncol=3, loc="upper left",
               bbox_to_anchor=(0.0, 5.02 / H), handlelength=1.2, handletextpad=0.4,
               columnspacing=0.8, borderaxespad=0.0)

    # key and toy example of (b), in the free area under (a)
    key_b = [Line2D([], [], color=BLUE, lw=1.8, label="Primary"),
             Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=INK2,
                    label="Observed only"),
             Line2D([], [], color=ORANGE, lw=1.8, label="Landmark"),
             Line2D([], [], ls="", marker="o", color=INK2, label="All 22 features")]
    fig.legend(handles=key_b, frameon=False, ncol=2, loc="upper left", title="Key for (b)",
               title_fontsize=FS, alignment="left", bbox_to_anchor=(0.0, 4.78 / H),
               handlelength=1.6, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0)
    toy = (f"Toy example for (b): two unrelated rankings of\n"
           f"4 observed features give ρ = {ex['0']:.2f}; adding 2 or 3\n"
           f"never-observed features scored 0 by both\n"
           f"gives ρ = {ex['2']:.2f} or {ex['3']:.2f}.")
    text_in(fig, H, 0.08, 3.62, toy, ha="left", va="bottom", color=INK, fontsize=FS,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f4f4f2", ec=GRID))

    # (b) top right, now using the full height of the top block
    text_in(fig, H, 3.35, 7.32, "(b) Structural zeros: observed vs all features", **title)
    panel_b(axes_in(fig, H, 4.35, 4.0, 2.1, 3.05))

    # (c) bottom, full width
    text_in(fig, H, 0.0, 3.42, "(c) Robustness of the inversion (rows below the first line: "
            "alternative faithfulness scores)", **title)
    panel_c(axes_in(fig, H, 1.75, 0.42, 1.6, 2.55), axes_in(fig, H, 4.1, 0.42, 1.6, 2.55), fig)
    save_fixed(fig, "figMain_audit")


# ── landmark: V4 timeline at the text width ────────────────────────
def landmark_timeline():
    H = 3.3
    fig = plt.figure(figsize=(W_IN, H))
    ax = fig.add_axes([0, 0, 1, 1])
    rows = [("Progressor, primary design", "pos", "primary"), ("Progressor, landmark design", "pos", "landmark"),
            ("Stable, primary design", "neg", "primary"), ("Stable, landmark design", "neg", "landmark")]
    visits = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    for i, (lab, grp, design) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([visits[0], visits[-1]], [y, y], color=GRID, lw=1.5, zorder=1)
        if grp == "pos":
            event = 6                                     # first dementia visit
            end = event - 1 if design == "primary" else event - 2.2
            ax.scatter([event], [y], marker="v", s=60, color=INK, zorder=4)
            ax.text(event, y + 0.26, "first dementia visit (label)", ha="center", fontsize=FS, color=INK2)
            if design == "landmark":
                ax.annotate("", xy=(end, y - 0.22), xytext=(event, y - 0.22),
                            arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
                ax.text((end + event) / 2, y - 0.45, "≥ 1 year", ha="center", fontsize=FS, color=INK2)
            colour = ORANGE
        else:
            event = 8                                     # last visit
            end = event if design == "primary" else event - 3
            ax.scatter([event], [y], marker="|", s=140, color=INK, zorder=4)
            ax.text(event, y + 0.26, "last visit", ha="center", fontsize=FS, color=INK2)
            ax.annotate("", xy=(event - 3, y - 0.22), xytext=(event, y - 0.22),
                        arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
            ax.text(event - 1.5, y - 0.45, "≥ 3 dementia-free years" + (" (inside the window)" if design == "primary" else " (after the window)"),
                    ha="center", fontsize=FS, color=INK2)
            colour = BLUE
        ax.add_patch(Rectangle((visits[0] - 0.15, y - 0.12), end - visits[0] + 0.3, 0.24, color=colour,
                               alpha=0.25, lw=0, zorder=2))
        vs = [v for v in visits if v <= end + 1e-9]
        ax.scatter(vs, [y] * len(vs), s=18, color=colour, zorder=3)
        later = [v for v in visits if v > end + 1e-9 and v != event]
        ax.scatter(later, [y] * len(later), s=18, facecolor="white", edgecolor=INK2, zorder=3)
        ax.text(-0.45, y, lab, ha="right", va="center", fontsize=FS, color=INK)
    ax.set_xlim(-4.15, 9.35); ax.set_ylim(-1.2, len(rows) - 0.55)
    ax.axis("off")
    ax.text(-4.05, -0.85, "Filled dots in the shaded band: visits in the input window.  Open dots: visits not used as input.\n"
            "Schematic, not to scale.", fontsize=FS, color=INK2, va="center")
    save_fixed(fig, "fig_landmark_timeline")


if __name__ == "__main__":
    which = sys.argv[1:] or ["main", "landmark"]
    for w in which:
        {"main": main_figure, "landmark": landmark_timeline}[w]()
