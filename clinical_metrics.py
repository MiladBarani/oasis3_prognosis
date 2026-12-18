"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
clinical_metrics.py: calibration and DCA for the paper  [v2.1]
==================================================================
The numbers of paper section 5.1b (ECE, Brier, mean probability, net benefit) were not
saved in any JSON before. This script computes them from the saved probabilities of all three
models on the shared test set (results/artifacts/test_probs.npz from confusion_consistent.py)
and builds the combined calibration + DCA figure (paper Figure 3) from the two existing figures.

ECE exactly as fig8_calibration in make_figures.py: 10 equal-width bins.
DCA exactly as s4_dca in make_figures_extended.py.

Run:
    python clinical_metrics.py [results]
Outputs:
    results/clinical_metrics.json
    results/figures/Fig_3_calibration_dca.png
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

MODELS = {"GRU-D": "GRU_D", "LightGBM": "LightGBM", "Transformer": "Transformer"}
NB_THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def reliability(y, prob, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns, ece = [], [], [], 0.0
    for i in range(bins):
        m = (prob >= edges[i]) & (prob < edges[i + 1] if i < bins - 1 else prob <= edges[i + 1])
        if m.sum() == 0:
            continue
        conf, acc = prob[m].mean(), y[m].mean()
        xs.append(float(conf)); ys.append(float(acc)); ns.append(int(m.sum()))
        ece += (m.sum() / len(y)) * abs(acc - conf)
    return float(ece), xs, ys, ns


def net_benefit(y, prob, pt):
    n = len(y)
    pred = prob >= pt
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    return float(tp / n - fp / n * (pt / (1 - pt)))


def treat_all(y, pt):
    prev = y.mean()
    return float(prev - (1 - prev) * (pt / (1 - pt)))


def compose_fig3(results: str):
    """Paper Figure 3: fig8_calibration (A) and ext_s4_dca (B) side by side with bold labels."""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager
    fig_dir = os.path.join(results, "figures")
    panels = [Image.open(os.path.join(fig_dir, f)).convert("RGB")
              for f in ("fig8_calibration.png", "ext_s4_dca.png")]
    h = max(im.height for im in panels)
    panels = [im.resize((round(im.width * h / im.height), h), Image.LANCZOS) for im in panels]
    gap, top = 60, 40
    canvas = Image.new("RGB", (sum(im.width for im in panels) + gap, h + top), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold")), size=int(h * 0.06))
    x = 0
    for label, im in zip("AB", panels):
        canvas.paste(im, (x, top))
        draw.text((x + 10, 5), label, fill="black", font=font)
        x += im.width + gap
    canvas.save(os.path.join(fig_dir, "Fig_3_calibration_dca.png"), dpi=(300, 300))


def run(results: str = "results"):
    d = np.load(os.path.join(results, "artifacts", "test_probs.npz"), allow_pickle=True)
    y = d["y_test"].astype(int)
    out = {"n_test": int(len(y)), "observed_rate": float(y.mean()), "calibration": {}, "dca": {}}

    for name, key in MODELS.items():
        p = d[key].astype(float)
        ece, xs, ys, ns = reliability(y, p)
        out["calibration"][name] = {
            "ece": ece, "brier": float(np.mean((p - y) ** 2)),
            "mean_pred": float(p.mean()), "mean_pred_minus_obs": float(p.mean() - y.mean()),
            "bins": {"mean_pred": xs, "observed": ys, "n": ns},
        }

    p = d["GRU_D"].astype(float)
    grid = np.linspace(0.01, 0.6, 80)
    nb = np.array([net_benefit(y, p, t) for t in grid])
    ta = np.array([treat_all(y, t) for t in grid])
    above_both = grid[(nb > ta) & (nb > 0)]
    out["dca"] = {
        "model": "GRU-D",
        "net_benefit": {str(t): net_benefit(y, p, t) for t in NB_THRESHOLDS},
        "treat_all": {str(t): treat_all(y, t) for t in NB_THRESHOLDS},
        "min_net_benefit_on_grid": float(nb.min()),
        "threshold_above_both_from": float(above_both.min()) if above_both.size else None,
        "threshold_above_both_to": float(above_both.max()) if above_both.size else None,
        "grid": [float(grid[0]), float(grid[-1]), len(grid)],
    }

    with open(os.path.join(results, "clinical_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    compose_fig3(results)

    for name, m in out["calibration"].items():
        print(f"  {name:12s} ECE={m['ece']:.3f}  Brier={m['brier']:.3f}  "
              f"mean pred={m['mean_pred']:.3f} (obs {y.mean():.3f})")
    print("  DCA GRU-D net benefit:", {k: round(v, 3) for k, v in out["dca"]["net_benefit"].items()})
    print(f"  ✅ {results}/clinical_metrics.json , {results}/figures/Fig_3_calibration_dca.png")
    return out


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "results")
