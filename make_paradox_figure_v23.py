"""
Release v2.3 (2026-10-26) | this file last changed in v2.3
make_paradox_figure_v23.py — File 13b/N  [v2.3, standalone]
==================================================================
Same sanity <-> faithfulness map as make_paradox_figure.py, without the
PASS / WEAK / FAIL bands (review item 6: the categorical verdicts were
removed from the paper; continuous similarities only).

Reads the locked v2.2 outputs; writes a NEW file and overwrites nothing.

Input : <results>/xai/sanity.json , <results>/xai/faithfulness.json
Output: <results>/figures/fig9_sanity_faithfulness_map_v2.3.png

Run:   python make_paradox_figure_v23.py [results_dir]
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_paradox_figure import METHOD_STYLE, _load


def run(res: str = "results") -> str:
    xai = os.path.join(res, "xai")
    fig_dir = os.path.join(res, "figures")
    out = os.path.join(fig_dir, "fig9_sanity_faithfulness_map_v2.3.png")
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists; refusing to overwrite")

    sanity = _load(f"{xai}/sanity.json")
    faith = _load(f"{xai}/faithfulness.json")
    methods = list(METHOD_STYLE.keys())

    # Same axes as the v2.2 figure (paper definitions):
    #   X = 1 - weight-randomization similarity (the quantity behind pi_san)
    #   Y = S_m = Del + Ins + Compr - Suff (Eq. score)
    full_sim = sanity["full_randomization_similarity"]
    x_of = {m: 1.0 - full_sim[m] for m in methods}
    pm = faith["per_method"]
    S = {m: pm[m]["deletion_aopc"] + pm[m]["insertion_aopc"]
            + pm[m]["comprehensiveness"] - pm[m]["sufficiency"] for m in methods}

    xs = list(x_of.values()); ys = list(S.values())
    xmin = min(xs) - 0.12; xmax = max(xs) + 0.08
    yr = max(ys) - min(ys) + 1e-9
    ymin = min(ys) - 0.25 * yr; ymax = max(ys) + 0.25 * yr

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    order_y = sorted(methods, key=lambda m: S[m])
    for rank, m in enumerate(order_y):
        st = METHOD_STYLE[m]
        x, y = x_of[m], S[m]
        ax.scatter(x, y, s=220, color=st["c"], edgecolor="white", lw=1.8, zorder=4)
        dy = -14 if rank % 2 == 0 else 10
        crowded = any(0 < x_of[o] - x < 0.2 and abs(S[o] - y) < 0.15 * yr
                      for o in methods if o != m)
        ax.annotate(f"{st['label']} ({y:.3f})", (x, y), xytext=(-10 if crowded else 10, dy),
                    textcoords="offset points", fontsize=9.2, ha="right" if crowded else "left",
                    va="center", color="#1a1a1a", zorder=5,
                    arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))

    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Model dependence  (1 − similarity to weight-randomized model)  →",
                  fontsize=10.5)
    ax.set_ylabel("Faithfulness composite  S = Del + Ins + Compr − Suff  →", fontsize=10.5)
    ax.set_title("Model dependence vs. faithfulness of GRU-D attribution methods",
                 fontsize=12.5, pad=12)
    ax.grid(alpha=0.16, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    os.makedirs(fig_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  [fig9 v2.3] saved: {out}")
    return out


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "results")
