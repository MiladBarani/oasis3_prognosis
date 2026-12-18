"""
Release v2.2 (2026-10-17) | this file last changed in v2.0
xai_grud.py: File 5/N  (scientific core of the paper)
==================================================================
Extracts explanations from GRU-D with five methods, measures the agreement between them on the whole
test set, estimates uncertainty with MC-Dropout, and tests the main hypothesis:

   "Do the XAI methods agree more with each other on samples where the model is confident and correct
    than on samples where it is uncertain or wrong?"

Five attribution methods (all at the feature level, aggregated over time):
   1. Saliency              |∂p/∂x|
   2. SmoothGrad            mean saliency over noisy copies
   3. Gradient × Input      |x · ∂p/∂x|
   4. Integrated Gradients   integral of the gradient from a zero baseline
   5. Occlusion             |Δp| when each feature is set to zero

Why not attention: our GRU-D has no attention head; more importantly, attention
weights are not a reliable explanation (the same point that your sanity check
shows). These five methods come from different families and their agreement is testable.

Input: results/artifacts/grud_model.keras , grud_test_data.npz  (from file 3)
Output: results/xai/  (per_patient_xai.json , agreement_matrix.csv ,
                      hypothesis.json)
"""

from __future__ import annotations

import json
import os
from itertools import combinations
from typing import Dict, List

import numpy as np
import tensorflow as tf
import keras
from scipy.stats import spearmanr, pointbiserialr

# Make sure GRUDCell is registered for loading the model
from grud_model import GRUDCell  # noqa: F401

RESULTS_DIR = "results"
XAI_DIR = os.path.join(RESULTS_DIR, "xai")
ART_DIR = os.path.join(RESULTS_DIR, "artifacts")

METHODS = ["saliency", "smoothgrad", "grad_input", "integrated_gradients", "occlusion"]


# ==================================================================
# Loading
# ==================================================================

def load_assets():
    model = keras.saving.load_model(os.path.join(ART_DIR, "grud_model.keras"))
    d = np.load(os.path.join(ART_DIR, "grud_test_data.npz"), allow_pickle=True)
    X = d["X_test"].astype(np.float32)             # (N, T, 3F)
    y = d["y_test"].astype(int)
    pid = d["pid_test"].astype(str)
    feats = list(d["feature_names"])
    F = len(feats)
    return model, X, y, pid, feats, F


# [v2] For each patient who never observed a feature, x enters GRU-D only as m·x;
# so the attribution of that feature is exactly zero in all methods and all models (even random ones).
# These structural zeros create shared tied ranks in Spearman and raise the agreement/similarity
# artificially. With OBSERVED_ONLY=True, the correlations are computed only on the
# observed features of each patient. (The "all features" value is also saved for comparison.)
OBSERVED_ONLY = os.environ.get("OASIS_OBSERVED_ONLY", "1") != "0"
MIN_OBS_FEATURES = 3


def observed_features(X, F) -> np.ndarray:
    """(N,F) boolean: was feature f observed at least once for patient i?"""
    return X[:, :, F:2 * F].sum(axis=1) > 0


def spearman_row(a, b, obs_row=None, observed_only=None) -> float:
    """Spearman between two attribution vectors of one patient; if needed, only on the observed features."""
    use_obs = OBSERVED_ONLY if observed_only is None else observed_only
    if use_obs and obs_row is not None:
        a = np.asarray(a)[obs_row]; b = np.asarray(b)[obs_row]
        if a.size < MIN_OBS_FEATURES:
            return float("nan")
    r, _ = spearmanr(a, b)
    return float(r)


def predict_prob(model, X) -> np.ndarray:
    return model(X, training=False).numpy().ravel()


# ==================================================================
# Gradient methods (on the first F input channels = values)
# ==================================================================

def _grad(model, X):
    x = tf.convert_to_tensor(X, tf.float32)
    with tf.GradientTape() as t:
        t.watch(x)
        p = model(x, training=False)
    return t.gradient(p, x).numpy()               # (N, T, 3F)


def saliency(model, X, F):
    g = _grad(model, X)[:, :, :F]
    return np.abs(g).sum(axis=1)                   # (N, F)


def smoothgrad(model, X, F, n=25, sigma=0.1, seed=0):
    rng = np.random.default_rng(seed)
    acc = np.zeros((X.shape[0], F))
    for _ in range(n):
        noise = np.zeros_like(X)
        # [v2] Noise only on the observed cells (mask=1). Before, it was also added to the padding steps;
        # those steps were then no longer all zero and the Masking layer processed them.
        noise[:, :, :F] = rng.normal(0, sigma, X[:, :, :F].shape) * X[:, :, F:2 * F]
        acc += np.abs(_grad(model, X + noise)[:, :, :F]).sum(axis=1)
    return acc / n


def grad_input(model, X, F):
    g = _grad(model, X)[:, :, :F]
    return np.abs(g * X[:, :, :F]).sum(axis=1)


def integrated_gradients(model, X, F, steps=32):
    X_base = X.copy(); X_base[:, :, :F] = 0.0
    diff = X - X_base                              # non-zero only in the first F channels
    acc = np.zeros_like(X)
    for a in np.linspace(0, 1, steps):
        acc += _grad(model, X_base + a * diff)
    ig = diff * (acc / steps)
    return np.abs(ig[:, :, :F]).sum(axis=1)


def occlusion(model, X, F):
    p_full = predict_prob(model, X)
    imp = np.zeros((X.shape[0], F))
    for f in range(F):
        Xo = X.copy(); Xo[:, :, f] = 0.0           # zero = mean (standardized data)
        imp[:, f] = np.abs(p_full - predict_prob(model, Xo))
    return imp


def compute_all_methods(model, X, F) -> Dict[str, np.ndarray]:
    print("  Computing the methods...")
    out = {}
    out["saliency"] = saliency(model, X, F);                  print("    ✓ saliency")
    out["smoothgrad"] = smoothgrad(model, X, F);              print("    ✓ smoothgrad")
    out["grad_input"] = grad_input(model, X, F);              print("    ✓ grad_input")
    out["integrated_gradients"] = integrated_gradients(model, X, F); print("    ✓ IG")
    out["occlusion"] = occlusion(model, X, F);                print("    ✓ occlusion")
    return out


# ==================================================================
# Agreement between methods
# ==================================================================

def pairwise_agreement(attr: Dict[str, np.ndarray], obs=None,
                       observed_only=None) -> np.ndarray:
    """Mean pairwise Spearman of the methods for each patient → (N,)."""
    N = next(iter(attr.values())).shape[0]
    pairs = list(combinations(METHODS, 2))
    per_patient = np.zeros(N)
    for i in range(N):
        rhos = []
        for a, b in pairs:
            r = spearman_row(attr[a][i], attr[b][i],
                             None if obs is None else obs[i], observed_only)
            if not np.isnan(r):
                rhos.append(r)
        per_patient[i] = np.mean(rhos) if rhos else np.nan
    return per_patient


def agreement_matrix(attr: Dict[str, np.ndarray], obs=None) -> np.ndarray:
    """Matrix of the mean agreement (over patients) between each pair of methods → (5,5)."""
    M = len(METHODS)
    mat = np.eye(M)
    for ai, a in enumerate(METHODS):
        for bi, b in enumerate(METHODS):
            if bi <= ai:
                continue
            rhos = [spearman_row(attr[a][i], attr[b][i],
                                 None if obs is None else obs[i])
                    for i in range(attr[a].shape[0])]
            rhos = [r for r in rhos if not np.isnan(r)]
            mat[ai, bi] = mat[bi, ai] = np.mean(rhos) if rhos else np.nan
    return mat


def bootstrap_mean_ci(x: np.ndarray, n_boot=1000, seed=42):   # [v2] 1000, as in paper section 4.6
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x), replace=True).mean() for _ in range(n_boot)]
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ==================================================================
# MC-Dropout uncertainty
# ==================================================================

def mc_dropout(model, X, n=50, seed=0) -> Dict[str, np.ndarray]:
    # [v2] tf.random.set_seed did not control the Dropout layer in Keras 3 → each run was different.
    keras.utils.set_random_seed(seed)
    samples = np.stack([model(X, training=True).numpy().ravel() for _ in range(n)], axis=0)
    mean = samples.mean(axis=0)
    std = samples.std(axis=0)
    eps = 1e-8
    entropy = -(mean * np.log(mean + eps) + (1 - mean) * np.log(1 - mean + eps))
    return {"mean": mean, "std": std, "entropy": entropy}


# ==================================================================
# Run
# ==================================================================

def run():
    os.makedirs(XAI_DIR, exist_ok=True)
    model, X, y, pid, feats, F = load_assets()
    print(f"  test: {X.shape}  features: {F}")

    attr = compute_all_methods(model, X, F)

    print("\n  Agreement between methods (Spearman)...")
    obs = observed_features(X, F)
    print(f"    Never-observed features per patient: mean {(~obs).sum(1).mean():.2f} of {F}"
          f"  (OBSERVED_ONLY={OBSERVED_ONLY})")
    agr = pairwise_agreement(attr, obs)
    a_mean, a_lo, a_hi = bootstrap_mean_ci(agr)
    print(f"    Mean pairwise agreement on the whole test set: {a_mean:.3f} (95% CI: {a_lo:.3f}–{a_hi:.3f})")
    agr_all = pairwise_agreement(attr, obs, observed_only=False)
    a_all = float(np.nanmean(agr_all))
    print(f"    (for comparison: on all 22 features, the paper method: {a_all:.3f})")

    mat = agreement_matrix(attr, obs)
    import pandas as pd
    pd.DataFrame(mat, index=METHODS, columns=METHODS).round(3).to_csv(
        os.path.join(XAI_DIR, "agreement_matrix.csv"))
    print("    Agreement matrix saved.")

    print("\n  MC-Dropout uncertainty (50 passes)...")
    unc = mc_dropout(model, X)
    prob = unc["mean"]
    pred = (prob >= 0.5).astype(int)
    correct = (pred == y).astype(int)

    # ── Test of the main hypothesis ──
    print("\n  ── Hypothesis test: agreement against uncertainty and correctness ──")
    valid = ~np.isnan(agr)
    r_unc, p_unc = spearmanr(agr[valid], unc["std"][valid])
    r_ent, p_ent = spearmanr(agr[valid], unc["entropy"][valid])
    r_cor, p_cor = pointbiserialr(correct[valid], agr[valid])
    agr_correct = agr[valid & (correct == 1)]
    agr_wrong = agr[valid & (correct == 0)]
    print(f"    agreement ↔ uncertainty(std) : Spearman ρ={r_unc:+.3f} (p={p_unc:.3g})")
    print(f"    agreement ↔ entropy          : Spearman ρ={r_ent:+.3f} (p={p_ent:.3g})")
    print(f"    agreement ↔ correctness      : point-biserial r={r_cor:+.3f} (p={p_cor:.3g})")
    print(f"    mean agreement (correct)     : {np.nanmean(agr_correct):.3f}  (n={len(agr_correct)})")
    print(f"    mean agreement (wrong)       : {np.nanmean(agr_wrong):.3f}  (n={len(agr_wrong)})")

    # ── Save per-patient ──
    patients = []
    for i in range(len(y)):
        patients.append({
            "pid": str(pid[i]),
            "y_true": int(y[i]),
            "prob": float(prob[i]),
            "pred": int(pred[i]),
            "correct": int(correct[i]),
            "uncertainty_std": float(unc["std"][i]),
            "entropy": float(unc["entropy"][i]),
            "xai_agreement": float(agr[i]) if not np.isnan(agr[i]) else None,
            "attributions": {m: attr[m][i].tolist() for m in METHODS},
        })
    with open(os.path.join(XAI_DIR, "per_patient_xai.json"), "w", encoding="utf-8") as f:
        json.dump({"feature_names": feats, "methods": METHODS, "patients": patients},
                  f, indent=2, ensure_ascii=False)

    hyp = {
        "mean_pairwise_agreement": a_mean,
        "agreement_ci": [a_lo, a_hi],
        "observed_only": bool(OBSERVED_ONLY),
        "mean_pairwise_agreement_all_features": a_all,
        "mean_never_observed_features_per_patient": float((~obs).sum(1).mean()),
        "agreement_vs_uncertainty_std": {"rho": float(r_unc), "p": float(p_unc)},
        "agreement_vs_entropy": {"rho": float(r_ent), "p": float(p_ent)},
        "agreement_vs_correctness": {"r": float(r_cor), "p": float(p_cor)},
        "mean_agreement_correct": float(np.nanmean(agr_correct)),
        "mean_agreement_wrong": float(np.nanmean(agr_wrong)),
        "agreement_matrix_methods": METHODS,
    }
    with open(os.path.join(XAI_DIR, "hypothesis.json"), "w", encoding="utf-8") as f:
        json.dump(hyp, f, indent=2, ensure_ascii=False)

    print(f"\n  ✅ Saved in {XAI_DIR}/ "
          f"(per_patient_xai.json, agreement_matrix.csv, hypothesis.json)")
    return hyp


if __name__ == "__main__":
    run()
