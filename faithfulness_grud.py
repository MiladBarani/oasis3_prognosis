"""
Release v2.2 (2026-10-17) | this file last changed in v2.0
faithfulness_grud.py — File 7/N
==================================================================
Faithfulness measurement of the five XAI methods on GRU-D.

Question: do the features that each method marks as "important" really affect the
model's prediction? This is independent of sanity: a method can fail the sanity
check but still explain the prediction behavior well (and this conflict is itself
a subtle scientific point).

Five metrics (consistent with T1-T5 of your file):
  1. Deletion AOPC      stepwise removal of important features → a faster drop of the prediction is better.
  2. Insertion AOPC     stepwise addition of important features from the baseline → faster growth is better.
  3. Comprehensiveness  removal of the top k% → a larger drop of the prediction is better.
  4. Sufficiency        keeping only the top k% → keeping more of the prediction is better (smaller drop).
  5. Faithfulness corr  correlation of the attribution with the real effect of single-feature removal → higher is better.

Removal baseline = zero (the data are standardized; zero = mean).

Input: results/artifacts/grud_model.keras , grud_test_data.npz
Output: results/xai/faithfulness.json
"""

from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np
from scipy.stats import spearmanr

from grud_model import GRUDCell  # noqa: F401
from xai_grud import (load_assets, predict_prob, compute_all_methods, METHODS,
                      observed_features, spearman_row)

XAI_DIR = os.path.join("results", "xai")
TOPK_FRAC = 0.20      # for comprehensiveness / sufficiency

# [v2] Target of the perturbation metrics. The attributions are absolute values (no sign), so the change
# of the probability of the "predicted class" must be measured (DeYoung et al. 2020; Samek et al. 2017).
# The earlier version always measured P(class 1); for the ~72% of patients with a negative prediction,
# removal of a truly important feature raised p and a "negative drop" was recorded.
#   "predicted" (v2 default) | "positive" (behavior of the paper version)
FAITH_TARGET = os.environ.get("OASIS_FAITH_TARGET", "predicted").strip().lower()
assert FAITH_TARGET in ("predicted", "positive")


def class_sign(p_full) -> np.ndarray:
    """+1 for patients with a positive prediction, −1 for negative (in predicted mode)."""
    if FAITH_TARGET == "positive":
        return np.ones_like(p_full)
    return np.where(p_full >= 0.5, 1.0, -1.0)


# ==================================================================
# Perturbation functions (on the first F input channels = values)
# ==================================================================

def remove_features(X, F, feats_per_patient):
    """For each patient, set the given features to zero."""
    Xp = X.copy()
    for i, fs in enumerate(feats_per_patient):
        if len(fs):
            Xp[i, :, list(fs)] = 0.0
    return Xp


def keep_only_features(X, F, feats_per_patient):
    """For each patient, set all values to zero except the given features."""
    Xp = X.copy()
    Xp[:, :, :F] = 0.0
    for i, fs in enumerate(feats_per_patient):
        if len(fs):
            Xp[i, :, list(fs)] = X[i, :, list(fs)]
    return Xp


# ==================================================================
# Metrics for one method
# ==================================================================

def deletion_aopc(model, X, F, order, p_full):
    """Stepwise removal from most to least important; AOPC = mean drop of the prediction."""
    N = X.shape[0]
    drops = np.zeros((N, F))
    for j in range(1, F + 1):
        feats = [order[i, :j] for i in range(N)]
        p = predict_prob(model, remove_features(X, F, feats))
        drops[:, j - 1] = class_sign(p_full) * (p_full - p)
    return float(drops.mean())


def insertion_aopc(model, X, F, order, p_full):
    """Stepwise addition from most to least important, from the baseline; AOPC = mean growth of the prediction."""
    N = X.shape[0]
    base = keep_only_features(X, F, [[] for _ in range(N)])
    p_base = predict_prob(model, base)
    rises = np.zeros((N, F))
    for j in range(1, F + 1):
        feats = [order[i, :j] for i in range(N)]
        p = predict_prob(model, keep_only_features(X, F, feats))
        rises[:, j - 1] = class_sign(p_full) * (p - p_base)
    return float(rises.mean())


def comprehensiveness(model, X, F, order, p_full, k):
    feats = [order[i, :k] for i in range(X.shape[0])]
    p = predict_prob(model, remove_features(X, F, feats))
    return float(np.mean(class_sign(p_full) * (p_full - p)))         # larger is better


def sufficiency(model, X, F, order, p_full, k):
    feats = [order[i, :k] for i in range(X.shape[0])]
    p = predict_prob(model, keep_only_features(X, F, feats))
    return float(np.mean(class_sign(p_full) * (p_full - p)))         # smaller is better (small drop)


def faithfulness_corr(attr, delta_p, obs=None):
    """Correlation of the attribution with the real effect of single-feature removal, mean over patients.

    Circularity warning: the ground truth (delta_p) is built by zeroing a single feature,
    which is *exactly* the definition of occlusion. So faithfulness_corr for occlusion
    is analytically equal to 1.0 (corr(x,x)) and is not a finding. This metric is
    not reported for occlusion (NaN), so that the table is not misleading.
    """
    rhos = []
    for i in range(attr.shape[0]):
        r = spearman_row(attr[i], delta_p[i], None if obs is None else obs[i])
        if not np.isnan(r):
            rhos.append(r)
    return float(np.mean(rhos)) if rhos else float("nan")


# Methods for which the delta_p ground truth is circular; they must be left out of F-corr.
FAITHCORR_EXCLUDE = {"occlusion"}


# ==================================================================
# Run
# ==================================================================

def run():
    os.makedirs(XAI_DIR, exist_ok=True)
    model, X, y, pid, feats, F = load_assets()
    print(f"  test: {X.shape}  features: {F}")
    p_full = predict_prob(model, X)
    obs = observed_features(X, F)
    print(f"  Metric target: FAITH_TARGET={FAITH_TARGET}")

    print("\n  Computing the attributions...")
    attr = compute_all_methods(model, X, F)

    # Real effect of single-feature removal (shared by all methods), computed once
    print("\n  Computing the single-feature removal effect (Δp for each feature)...")
    delta_p = np.zeros((X.shape[0], F))
    for f in range(F):
        Xo = X.copy(); Xo[:, :, f] = 0.0
        delta_p[:, f] = np.abs(p_full - predict_prob(model, Xo))

    k = max(1, int(round(TOPK_FRAC * F)))
    print(f"  k for comprehensiveness/sufficiency: {k} features (top {int(TOPK_FRAC*100)}%)\n")

    results = {}
    print(f"  {'Method':22s} {'Del-AOPC↑':>9s} {'Ins-AOPC↑':>9s} "
          f"{'Compr↑':>8s} {'Suff↓':>7s} {'F-corr↑':>8s}")
    for m in METHODS:
        order = np.argsort(-attr[m], axis=1)        # most to least important
        d = deletion_aopc(model, X, F, order, p_full)
        ins = insertion_aopc(model, X, F, order, p_full)
        comp = comprehensiveness(model, X, F, order, p_full, k)
        suff = sufficiency(model, X, F, order, p_full, k)
        # Occlusion is left out of F-corr (circular with delta_p)
        fc = float("nan") if m in FAITHCORR_EXCLUDE else faithfulness_corr(attr[m], delta_p, obs)
        results[m] = {"deletion_aopc": d, "insertion_aopc": ins,
                      "comprehensiveness": comp, "sufficiency": suff,
                      "faithfulness_corr": fc}
        fc_str = "  n/a" if np.isnan(fc) else f"{fc:>8.3f}"
        print(f"  {m:22s} {d:>9.3f} {ins:>9.3f} {comp:>8.3f} {suff:>7.3f} {fc_str}")

    # [v2] Composite score as in Eq. (score) of the paper: S = Del + Ins + Compr − Suff, without F-corr.
    # The earlier version added F-corr and set it to zero for occlusion (the penalty that
    # the paper explicitly says is not applied) → occlusion was ranked last by mistake.
    def score(r):
        return (r["deletion_aopc"] + r["insertion_aopc"] + r["comprehensiveness"]
                - r["sufficiency"])
    ranked = sorted(METHODS, key=lambda m: score(results[m]), reverse=True)
    print(f"\n  Faithfulness ranking (best first): {ranked}")

    out = {"topk_frac": TOPK_FRAC, "k": k, "per_method": results,
           "faithfulness_ranking": ranked,
           "composite_S": {m: score(results[m]) for m in METHODS},
           "faith_target": FAITH_TARGET,
           "faithcorr_excluded": sorted(FAITHCORR_EXCLUDE),
           "note": ("Del/Ins/Compr/F-corr: larger is better; Suff: smaller is better. "
                    "F-corr is not reported for occlusion (circular with the ground truth).")}
    with open(os.path.join(XAI_DIR, "faithfulness.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ Saved: {XAI_DIR}/faithfulness.json")
    return out


if __name__ == "__main__":
    run()