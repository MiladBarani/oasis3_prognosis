"""
Release v2.2 (2026-10-17) | this file last changed in v2.2
make_paradox_figure.py — File 13/N
==================================================================
Signature figure of the paper: "sanity ↔ faithfulness map".

Aim: to show the "IG Paradox" at a glance: the methods that are the most faithful
(high faithfulness) are not necessarily the most valid in terms of sanity. Each method is one
point in the two-dimensional plane:

  X axis = sanity validity  = 1 − similarity(original↔random)   (larger = better)
  Y axis = faithfulness (normalized, combination of Del/Ins/Compr)  (larger = better)

Four quadrants:
  top-right   : both faithful and valid  → the ideal method
  top-left    : faithful but not valid   → "paradox" (IG is here)
  bottom-right: valid but less faithful
  bottom-left : neither

Input: results/xai/sanity.json , faithfulness.json
Output: results/figures/fig9_sanity_faithfulness_map.png
"""

from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results"
XAI = os.path.join(RES, "xai")
FIG = os.path.join(RES, "figures")

# Deliberate palette: one hue for each method family, apart from the usual default colors.
METHOD_STYLE = {
    "saliency":             {"c": "#3f7cac", "label": "Saliency"},
    "smoothgrad":           {"c": "#5fa8d3", "label": "SmoothGrad"},
    "grad_input":           {"c": "#c1666b", "label": "Gradient×Input"},
    "integrated_gradients": {"c": "#8b2635", "label": "Integrated Gradients"},
    "occlusion":            {"c": "#6a8532", "label": "Occlusion"},
}


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run():
    os.makedirs(FIG, exist_ok=True)
    sanity = _load(f"{XAI}/sanity.json")
    faith = _load(f"{XAI}/faithfulness.json")

    methods = list(METHOD_STYLE.keys())

    # [v2] The axes follow the paper definitions exactly:
    #   X = 1 − similarity under weight randomization (the π_san measure; before, it was the mean of two tests)
    #   Y = S_m = Del + Ins + Compr − Suff (Eq. score; before, −Suff was left out and min-max scaling was used,
    #       which showed the order of Grad×Input and Occlusion reversed)
    full_sim = sanity["full_randomization_similarity"]
    sanity_validity = {m: 1.0 - full_sim[m] for m in methods}
    pm = faith["per_method"]
    S = {m: pm[m]["deletion_aopc"] + pm[m]["insertion_aopc"]
            + pm[m]["comprehensiveness"] - pm[m]["sufficiency"] for m in methods}

    # Sanity thresholds as in verdict(): sim<0.30 → PASS , sim<0.60 → WEAK
    x_pass, x_weak = 0.70, 0.40
    xs = list(sanity_validity.values()); ys = list(S.values())
    xmin = min(min(xs) - 0.05, x_weak - 0.14); xmax = max(max(xs), x_pass) + 0.05
    yr = max(ys) - min(ys) + 1e-9
    ymin = min(ys) - 0.25 * yr; ymax = max(ys) + 0.25 * yr

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    ax.axvspan(x_pass, xmax, color="#edf3ec", zorder=0)
    ax.axvspan(x_weak, x_pass, color="#f7f5ea", zorder=0)
    ax.axvline(x_pass, color="#2e8b57", lw=1.2, ls="--", zorder=1)
    ax.axvline(x_weak, color="#b8a03a", lw=1.0, ls=":", zorder=1)
    ax.text(x_pass + 0.005, ymax, "sanity PASS\n(sim < 0.30)", fontsize=8.5,
            color="#2e6b3a", va="top", ha="left")
    ax.text(x_weak + 0.005, ymax, "WEAK\n(0.30 ≤ sim < 0.60)", fontsize=8.5,
            color="#7a6a20", va="top", ha="left")
    ax.text(xmin + 0.005, ymax, "FAIL\n(sim ≥ 0.60)", fontsize=8.5,
            color="#8b2635", va="top", ha="left")

    # Labels: offset by the rank of y so that each label stays next to its own point (no swapping)
    order_y = sorted(methods, key=lambda m: S[m])
    for rank, m in enumerate(order_y):
        st = METHOD_STYLE[m]
        x, y = sanity_validity[m], S[m]
        ax.scatter(x, y, s=220, color=st["c"], edgecolor="white", lw=1.8, zorder=4)
        dy = -14 if rank % 2 == 0 else 10
        # [v2.2] If another point is close and to the right, the label goes to the left so that it does not overlap it
        crowded = any(0 < sanity_validity[o] - x < 0.2 and abs(S[o] - y) < 0.15 * yr
                      for o in methods if o != m)
        ax.annotate(f"{st['label']} ({y:.3f})", (x, y), xytext=(-10 if crowded else 10, dy),
                    textcoords="offset points", fontsize=9.2, ha="right" if crowded else "left",
                    va="center", color="#1a1a1a", zorder=5,
                    arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))

    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Sanity validity  (1 − similarity to weight-randomized model)  →",
                  fontsize=10.5)
    ax.set_ylabel("Faithfulness composite  S = Del + Ins + Compr − Suff  →", fontsize=10.5)
    ax.set_title("Sanity validity vs. faithfulness of GRU-D attribution methods",
                 fontsize=12.5, pad=12)
    ax.grid(alpha=0.16, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(f"{FIG}/fig9_sanity_faithfulness_map.png", dpi=300)
    plt.close(fig)
    print(f"  [fig9] ✓ sanity↔faithfulness map saved: "
          f"{FIG}/fig9_sanity_faithfulness_map.png")


if __name__ == "__main__":
    run()