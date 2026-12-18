"""
Release v2.2 (2026-10-17) | this file last changed in v2.0
triax_bootstrap.py: step 2: stability of the sanity↔faithfulness reversal (bootstrap over patients)
==================================================================
On the same saved representative model (results/artifacts/grud_model.keras):
  Axis 2 (sanity): for each patient, the Spearman similarity between the explanation of the original model and
                   that of the random model, exactly with randomized_like from sanity_grud.py
                   and the same 5 seeds (123, 321, 777, 999, 2024).
  Axis 3 (faithfulness): for each patient, S = Del + Ins + Compr − Suff,
                   exactly with the functions of faithfulness_grud.py and the same k = round(0.2·F) = 4.
Then the patients are resampled with replacement B times, and each time ρ(π_san, π_faith)
is computed again.

No existing file changes; functions are only imported from xai_grud, sanity_grud and
faithfulness_grud.

Paths: the script sets the working folder to its own folder, so the file must be in the
project root (next to xai_grud.py). The full results path is printed at the start.

Run:
    python triax_bootstrap.py

Output: results/xai/triax_bootstrap.json
"""

from __future__ import annotations

import json
import os
import sys

# ── Working folder = the folder of this script (independent of where it is run from) ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

import numpy as np
from scipy.stats import spearmanr, rankdata

sys.stdout.reconfigure(encoding="utf-8")

from grud_model import GRUDCell  # noqa: F401
from xai_grud import load_assets, predict_prob, METHODS, observed_features, spearman_row
from sanity_grud import randomized_like, all_methods
from faithfulness_grud import remove_features, keep_only_features, TOPK_FRAC, class_sign

RESULTS_DIR = os.path.join(BASE_DIR, "results")
XAI_DIR = os.path.join(RESULTS_DIR, "xai")
RAND_SEEDS = [123, 321, 777, 999, 2024]      # the same seeds as sanity_grud.py
B_BOOT = 1000
BOOT_SEED = 42
PURE_GRADIENT = ("saliency", "smoothgrad")
INPUT_WEIGHTED = ("grad_input", "integrated_gradients")


# ==================================================================
# Ranking and stability metrics
# ==================================================================

def discordance(sim, S):
    """ρ between π_san (sim ascending) and π_faith (S descending), the definition of §3.6.4."""
    r_san = rankdata([sim[m] for m in METHODS])
    r_faith = rankdata([-S[m] for m in METHODS])
    return float(spearmanr(r_san, r_faith).correlation)


def family_reversal(sim, S):
    """Both input-weighted methods are both more faithful than both pure-gradient methods
    (higher S) and less model-dependent (higher sim)."""
    faith = all(S[a] > S[b] for a in INPUT_WEIGHTED for b in PURE_GRADIENT)
    sanity = all(sim[a] > sim[b] for a in INPUT_WEIGHTED for b in PURE_GRADIENT)
    return bool(faith and sanity)


def order(d, descending):
    return tuple(sorted(METHODS, key=lambda m: -d[m] if descending else d[m]))


# ==================================================================
# Per-patient values
# ==================================================================

def per_patient_spearman(a, b, obs=None):
    out = np.full(a.shape[0], np.nan)
    for i in range(a.shape[0]):
        r = spearman_row(a[i], b[i], None if obs is None else obs[i])   # [v2]
        if not np.isnan(r):
            out[i] = r
    return out


def per_patient_S(model, X, F, attr_m, p_full, k):
    """S_i = Del_i + Ins_i + Compr_i − Suff_i ; its mean over patients is exactly
    equal to the value from faithfulness_grud.py."""
    N = X.shape[0]
    order_ = np.argsort(-attr_m, axis=1)
    sg = class_sign(p_full)          # [v2] probability of the predicted class
    p_base = predict_prob(model, keep_only_features(X, F, [[] for _ in range(N)]))
    drops = np.zeros((N, F)); rises = np.zeros((N, F))
    for j in range(1, F + 1):
        feats = [order_[i, :j] for i in range(N)]
        drops[:, j - 1] = sg * (p_full - predict_prob(model, remove_features(X, F, feats)))
        rises[:, j - 1] = sg * (predict_prob(model, keep_only_features(X, F, feats)) - p_base)
    feats_k = [order_[i, :k] for i in range(N)]
    compr = sg * (p_full - predict_prob(model, remove_features(X, F, feats_k)))
    suff = sg * (p_full - predict_prob(model, keep_only_features(X, F, feats_k)))
    return drops.mean(1) + rises.mean(1) + compr - suff


# ==================================================================
# Run
# ==================================================================

def run():
    print(f"  Project folder : {BASE_DIR}")
    print(f"  Results folder : {RESULTS_DIR}")
    for need in ["artifacts/grud_model.keras", "artifacts/grud_test_data.npz",
                 "xai/sanity.json", "xai/faithfulness.json"]:
        path = os.path.join(RESULTS_DIR, *need.split("/"))
        print(f"    {'✓' if os.path.exists(path) else '✗ not found'}  {path}")
        if not os.path.exists(path):
            sys.exit("  ❌ A required file was not found; put the script in the project root.")

    model, X, y, pid, feats, F = load_assets()
    T = X.shape[1]
    k = max(1, int(round(TOPK_FRAC * F)))
    N, M = X.shape[0], len(METHODS)
    print(f"\n  test: {X.shape}  F={F}  k={k}  seeds={RAND_SEEDS}  B={B_BOOT}")

    # ── Explanations of the original model (the same all_methods that sanity_grud uses) ──
    print("\n  [1/3] Explanations of the original model...")
    orig = all_methods(model, X, F)
    p_full = predict_prob(model, X)
    obs = observed_features(X, F)

    # ── Axis 2: per-patient sim on 5 random models ──
    print("  [2/3] Axis 2: random models (5 seeds)...")
    sims = np.full((len(RAND_SEEDS), N, M), np.nan)
    for r, s in enumerate(RAND_SEEDS):
        rand = randomized_like(model, T, F, seed=s)
        rand_attr = all_methods(rand, X, F)
        for j, m in enumerate(METHODS):
            sims[r, :, j] = per_patient_spearman(orig[m], rand_attr[m], obs)
        print(f"        seed {s} ✓")
    # Point estimate, exactly as in sanity_grud: mean over seeds of (mean over patients)
    sim_point = {m: float(np.mean([np.nanmean(sims[r, :, j]) for r in range(len(RAND_SEEDS))]))
                 for j, m in enumerate(METHODS)}
    sim_pp = np.nanmean(sims, axis=0)                               # (N, M)
    sim_pp = np.where(np.isnan(sim_pp), np.nanmean(sim_pp, axis=0), sim_pp)

    # ── Axis 3: per-patient S ──
    print("  [3/3] Axis 3: faithfulness for each patient...")
    S_pp = np.column_stack([per_patient_S(model, X, F, orig[m], p_full, k) for m in METHODS])
    S_point = {m: float(S_pp[:, j].mean()) for j, m in enumerate(METHODS)}

    # ── Check against the locked JSON files ──
    san = json.load(open(os.path.join(XAI_DIR, "sanity.json"), encoding="utf-8"))
    fai = json.load(open(os.path.join(XAI_DIR, "faithfulness.json"), encoding="utf-8"))["per_method"]
    S_locked = {m: fai[m]["deletion_aopc"] + fai[m]["insertion_aopc"]
                + fai[m]["comprehensiveness"] - fai[m]["sufficiency"] for m in METHODS}
    sim_locked = san["full_randomization_similarity"]
    check = {m: {"sim_here": sim_point[m], "sim_locked": sim_locked[m],
                 "S_here": S_point[m], "S_locked": S_locked[m]} for m in METHODS}
    d_sim = max(abs(sim_point[m] - sim_locked[m]) for m in METHODS)
    d_S = max(abs(S_point[m] - S_locked[m]) for m in METHODS)

    rho_point = discordance(sim_point, S_point)

    # ── Bootstrap over patients ──
    rng = np.random.default_rng(BOOT_SEED)
    rhos, fam, same_faith, same_san = [], [], [], []
    o_faith = order(S_point, True); o_san = order(sim_point, False)
    for _ in range(B_BOOT):
        idx = rng.integers(0, N, N)
        sim_b = dict(zip(METHODS, sim_pp[idx].mean(0)))
        S_b = dict(zip(METHODS, S_pp[idx].mean(0)))
        rhos.append(discordance(sim_b, S_b))
        fam.append(family_reversal(sim_b, S_b))
        same_faith.append(order(S_b, True) == o_faith)
        same_san.append(order(sim_b, False) == o_san)
    rhos = np.array(rhos)
    vals, counts = np.unique(np.round(rhos, 1), return_counts=True)

    out = {
        "n_patients": int(N), "k": k, "rand_seeds": RAND_SEEDS, "B": B_BOOT,
        "point": {"sim_m": sim_point, "S_m": S_point, "rho": rho_point,
                  "family_reversal": family_reversal(sim_point, S_point),
                  "pi_san": list(o_san), "pi_faith": list(o_faith)},
        "check_vs_locked": {"max_abs_diff_sim": d_sim, "max_abs_diff_S": d_S, "per_method": check},
        "bootstrap": {
            "rho_mean": float(rhos.mean()),
            "rho_median": float(np.median(rhos)),
            "rho_ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))],
            "p_rho_negative": float((rhos < 0).mean()),
            "rho_distribution": {f"{v:+.1f}": int(c) for v, c in zip(vals, counts)},
            "p_family_reversal": float(np.mean(fam)),
            "p_same_faith_order": float(np.mean(same_faith)),
            "p_same_sanity_order": float(np.mean(same_san)),
        },
        "note": ("π_san from weight randomization only (as in the paper); label randomization "
                 "is a single retrained model and is not bootstrapped."),
    }
    path = os.path.join(XAI_DIR, "triax_bootstrap.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ── Report ──
    b = out["bootstrap"]
    print("\n  " + "=" * 64)
    print("  Check against the locked files (must be almost zero):")
    print(f"    max|sim − sanity.json|       = {d_sim:.2e}  {'✅' if d_sim < 1e-3 else '⚠'}")
    print(f"    max|S − faithfulness.json|   = {d_S:.2e}  {'✅' if d_S < 1e-3 else '⚠'}")
    print(f"\n  Point ρ = {rho_point:+.2f}   (paper: −0.80)")
    print(f"  π_san   : {' < '.join(o_san)}")
    print(f"  π_faith : {' > '.join(o_faith)}")
    print(f"\n  bootstrap (B={B_BOOT}):")
    print(f"    Median ρ = {b['rho_median']:+.2f}   95% CI [{b['rho_ci95'][0]:+.2f}, {b['rho_ci95'][1]:+.2f}]")
    print(f"    P(ρ < 0)                 = {b['p_rho_negative']:.3f}")
    print(f"    P(family-level reversal)  = {b['p_family_reversal']:.3f}")
    print(f"    P(same faith order)       = {b['p_same_faith_order']:.3f}")
    print(f"    P(same sanity order)      = {b['p_same_sanity_order']:.3f}")
    print(f"    Distribution of ρ: {b['rho_distribution']}")
    print(f"\n  ✅ Saved: {path}")


if __name__ == "__main__":
    run()
