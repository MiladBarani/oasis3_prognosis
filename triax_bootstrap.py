"""
Release v2.1 (2026-10-17) | this file last changed in v2.0
triax_bootstrap.py — گامِ ۲: پایداریِ وارونگیِ sanity↔faithfulness (bootstrap روی بیماران)
==================================================================
روی همان مدلِ نمایندهٔ ذخیره‌شده (results/artifacts/grud_model.keras):
  Axis 2 (sanity): برای هر بیمار، شباهتِ Spearman بین توضیحِ مدلِ اصلی و
                   مدلِ تصادفی — دقیقاً با randomized_like از sanity_grud.py
                   و همان ۵ seed (123, 321, 777, 999, 2024).
  Axis 3 (faithfulness): برای هر بیمار، S = Del + Ins + Compr − Suff —
                   دقیقاً با توابعِ faithfulness_grud.py و همان k = round(0.2·F) = 4.
سپس B بار بیماران با جایگذاری نمونه‌گیری می‌شوند و هر بار ρ(π_san, π_faith)
از نو حساب می‌شود.

هیچ فایلِ موجودی تغییر نمی‌کند؛ فقط از xai_grud, sanity_grud, faithfulness_grud
تابع import می‌شود.

مسیرها: اسکریپت پوشهٔ کاری را روی پوشهٔ خودش می‌گذارد؛ پس فایل باید در ریشهٔ
پروژه (کنارِ xai_grud.py) باشد. مسیرِ کاملِ results در شروع چاپ می‌شود.

اجرا:
    python triax_bootstrap.py

خروجی: results/xai/triax_bootstrap.json
"""

from __future__ import annotations

import json
import os
import sys

# ── پوشهٔ کاری = پوشهٔ همین اسکریپت (مستقل از جایی که اجرا می‌شود) ──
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
RAND_SEEDS = [123, 321, 777, 999, 2024]      # همان seedهای sanity_grud.py
B_BOOT = 1000
BOOT_SEED = 42
PURE_GRADIENT = ("saliency", "smoothgrad")
INPUT_WEIGHTED = ("grad_input", "integrated_gradients")


# ==================================================================
# رتبه‌بندی و معیارهای پایداری
# ==================================================================

def discordance(sim, S):
    """ρ بین π_san (sim صعودی) و π_faith (S نزولی) — همان تعریفِ §3.6.4."""
    r_san = rankdata([sim[m] for m in METHODS])
    r_faith = rankdata([-S[m] for m in METHODS])
    return float(spearmanr(r_san, r_faith).correlation)


def family_reversal(sim, S):
    """هر دو روشِ input-weighted از هر دو روشِ pure-gradient هم وفادارترند
    (S بیشتر) و هم کمتر model-dependent (sim بیشتر)."""
    faith = all(S[a] > S[b] for a in INPUT_WEIGHTED for b in PURE_GRADIENT)
    sanity = all(sim[a] > sim[b] for a in INPUT_WEIGHTED for b in PURE_GRADIENT)
    return bool(faith and sanity)


def order(d, descending):
    return tuple(sorted(METHODS, key=lambda m: -d[m] if descending else d[m]))


# ==================================================================
# مقادیرِ هر بیمار
# ==================================================================

def per_patient_spearman(a, b, obs=None):
    out = np.full(a.shape[0], np.nan)
    for i in range(a.shape[0]):
        r = spearman_row(a[i], b[i], None if obs is None else obs[i])   # [v2]
        if not np.isnan(r):
            out[i] = r
    return out


def per_patient_S(model, X, F, attr_m, p_full, k):
    """S_i = Del_i + Ins_i + Compr_i − Suff_i ؛ میانگینِ آن روی بیماران دقیقاً
    برابرِ مقدارِ faithfulness_grud.py است."""
    N = X.shape[0]
    order_ = np.argsort(-attr_m, axis=1)
    sg = class_sign(p_full)          # [v2] احتمال کلاس پیش‌بینی‌شده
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
# اجرا
# ==================================================================

def run():
    print(f"  پوشهٔ پروژه : {BASE_DIR}")
    print(f"  پوشهٔ نتایج : {RESULTS_DIR}")
    for need in ["artifacts/grud_model.keras", "artifacts/grud_test_data.npz",
                 "xai/sanity.json", "xai/faithfulness.json"]:
        path = os.path.join(RESULTS_DIR, *need.split("/"))
        print(f"    {'✓' if os.path.exists(path) else '✗ پیدا نشد'}  {path}")
        if not os.path.exists(path):
            sys.exit("  ❌ فایلِ لازم پیدا نشد؛ اسکریپت را در ریشهٔ پروژه بگذارید.")

    model, X, y, pid, feats, F = load_assets()
    T = X.shape[1]
    k = max(1, int(round(TOPK_FRAC * F)))
    N, M = X.shape[0], len(METHODS)
    print(f"\n  test: {X.shape}  F={F}  k={k}  seeds={RAND_SEEDS}  B={B_BOOT}")

    # ── توضیح‌های مدلِ اصلی (همان all_methods که sanity_grud استفاده می‌کند) ──
    print("\n  [1/3] توضیح‌های مدلِ اصلی...")
    orig = all_methods(model, X, F)
    p_full = predict_prob(model, X)
    obs = observed_features(X, F)

    # ── Axis 2: per-patient sim روی ۵ مدلِ تصادفی ──
    print("  [2/3] Axis 2 — مدل‌های تصادفی (۵ seed)...")
    sims = np.full((len(RAND_SEEDS), N, M), np.nan)
    for r, s in enumerate(RAND_SEEDS):
        rand = randomized_like(model, T, F, seed=s)
        rand_attr = all_methods(rand, X, F)
        for j, m in enumerate(METHODS):
            sims[r, :, j] = per_patient_spearman(orig[m], rand_attr[m], obs)
        print(f"        seed {s} ✓")
    # نقطه‌ای، دقیقاً مثلِ sanity_grud: میانگین روی seedها از (میانگین روی بیماران)
    sim_point = {m: float(np.mean([np.nanmean(sims[r, :, j]) for r in range(len(RAND_SEEDS))]))
                 for j, m in enumerate(METHODS)}
    sim_pp = np.nanmean(sims, axis=0)                               # (N, M)
    sim_pp = np.where(np.isnan(sim_pp), np.nanmean(sim_pp, axis=0), sim_pp)

    # ── Axis 3: per-patient S ──
    print("  [3/3] Axis 3 — faithfulness برای هر بیمار...")
    S_pp = np.column_stack([per_patient_S(model, X, F, orig[m], p_full, k) for m in METHODS])
    S_point = {m: float(S_pp[:, j].mean()) for j, m in enumerate(METHODS)}

    # ── کنترل با JSONهای قفل‌شده ──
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

    # ── bootstrap روی بیماران ──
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

    # ── گزارش ──
    b = out["bootstrap"]
    print("\n  " + "=" * 64)
    print("  کنترل با فایل‌های قفل‌شده (باید تقریباً صفر باشد):")
    print(f"    max|sim − sanity.json|       = {d_sim:.2e}  {'✅' if d_sim < 1e-3 else '⚠'}")
    print(f"    max|S − faithfulness.json|   = {d_S:.2e}  {'✅' if d_S < 1e-3 else '⚠'}")
    print(f"\n  ρ نقطه‌ای = {rho_point:+.2f}   (مقاله: −0.80)")
    print(f"  π_san   : {' < '.join(o_san)}")
    print(f"  π_faith : {' > '.join(o_faith)}")
    print(f"\n  bootstrap (B={B_BOOT}):")
    print(f"    ρ میانه = {b['rho_median']:+.2f}   95% CI [{b['rho_ci95'][0]:+.2f}, {b['rho_ci95'][1]:+.2f}]")
    print(f"    P(ρ < 0)                 = {b['p_rho_negative']:.3f}")
    print(f"    P(وارونگیِ خانواده‌ای)     = {b['p_family_reversal']:.3f}")
    print(f"    P(همان ترتیبِ faith)      = {b['p_same_faith_order']:.3f}")
    print(f"    P(همان ترتیبِ sanity)     = {b['p_same_sanity_order']:.3f}")
    print(f"    توزیعِ ρ: {b['rho_distribution']}")
    print(f"\n  ✅ ذخیره شد: {path}")


if __name__ == "__main__":
    run()
