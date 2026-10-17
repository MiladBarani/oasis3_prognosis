"""
Release v2.1 (2026-10-17) | this file last changed in v2.1
confusion_consistent.py — گامِ ۱: confusion matrix هم‌راستا با جدول ۲
==================================================================
مشکل: confusion_matrices.py مدل‌های GRU-D و Transformer را دوباره آموزش
می‌دهد؛ به‌خاطرِ non-determinismِ backend، شکلِ ۶ از مدلی متفاوت با جدول ۲
آمده است.

راه‌حل (هیچ فایلِ موجودی تغییر نمی‌کند):
  GRU-D        ← همان مدلِ ذخیره‌شدهٔ results/artifacts/grud_model.keras
                 (همان مدلِ جدول ۲، شکل ۴ و تحلیل‌های XAI) با پیش‌بینیِ قطعی.
  LightGBM     ← قطعی است؛ مثلِ قبل آموزش می‌بیند.
  Transformer  ← یک‌بار آموزش؛ *همهٔ* معیارها (جدول ۲ + confusion) از همین
                 یک اجرا. مدل و احتمال‌ها ذخیره می‌شوند.

اجرا:
    python confusion_consistent.py data\\integrated_data.csv

خروجی‌ها:
    results/confusion_consistent.json                  همهٔ معیارها + مقایسه با JSONهای قبلی
    results/artifacts/test_probs.npz                   احتمال‌های هر سه مدل روی test
    results/artifacts/transformer_model.keras          مدلِ Transformer (برای بازتولید)
    results/figures/fig10_confusion_matrices_consistent.png
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

from oasis_prognosis_data import (
    build_prognosis_dataset, patient_level_split, LeakFreeImputerScaler,
)
from lgbm_baseline import build_tabular_features, make_lgbm, binary_metrics, bootstrap_ci
from grud_model import GRUDCell  # noqa: F401  (ثبتِ custom layer)
import transformer_ablation as tfm
from confusion_matrices import cm_stats, draw_panel, MODEL_COLOR, THRESHOLD

RANDOM_STATE = 42
RESULTS = "results"
ART = os.path.join(RESULTS, "artifacts")
FIG = os.path.join(RESULTS, "figures")
ORDER = ["LightGBM", "GRU-D", "Transformer"]
CHECK_KEYS = ["roc_auc", "pr_auc", "balanced_accuracy", "mcc", "sensitivity", "specificity"]


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def full_metrics(y, prob):
    """معیارهای جدول ۲ + CIِ bootstrap + confusion، همه از یک بردارِ احتمال."""
    m = binary_metrics(y, prob)
    _, auc_lo, auc_hi = bootstrap_ci(y, prob, "roc_auc")
    _, ap_lo, ap_hi = bootstrap_ci(y, prob, "pr_auc")
    return {"metrics": m,
            "ci": {"roc_auc": [auc_lo, auc_hi], "pr_auc": [ap_lo, ap_hi]},
            "confusion": cm_stats(y, prob, THRESHOLD)}


def paired_comparison(y, probs, n_boot=2000, seed=42):
    """[v2] bootstrap جفتی (همان بیماران) برای اختلاف ROC-AUC بین مدل‌ها.
    هم‌پوشانیِ CIهای حاشیه‌ای آزمونِ اختلاف نیست."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    out = {}
    pairs = [("LightGBM", "GRU-D"), ("LightGBM", "Transformer"), ("GRU-D", "Transformer")]
    n = len(y)
    for a, b in pairs:
        diffs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if len(np.unique(y[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y[idx], probs[a][idx]) - roc_auc_score(y[idx], probs[b][idx]))
        diffs = np.array(diffs)
        point = roc_auc_score(y, probs[a]) - roc_auc_score(y, probs[b])
        out[f"{a}_minus_{b}"] = {"auc_diff": float(point),
                                 "ci95": [float(np.percentile(diffs, 2.5)),
                                          float(np.percentile(diffs, 97.5))],
                                 "p_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(),
                                                                       (diffs >= 0).mean())))}
    return out


def matched_sensitivity(y, probs, ref="GRU-D"):
    """[v2] مقایسهٔ نقطهٔ کار در حساسیتِ برابر: آستانهٔ هر مدل طوری انتخاب می‌شود که
    حداقل همان تعداد TP مدلِ مرجع (در آستانهٔ ۰.۵) را بدهد؛ سپس FPها مقایسه می‌شوند.
    (آستانهٔ ۰.۵ برای مدل‌هایی با وزن‌دهی کلاسِ متفاوت قابل‌مقایسه نیست.)"""
    tp_ref = int(((probs[ref] >= THRESHOLD) & (y == 1)).sum())
    out = {"reference_model": ref, "reference_tp_at_0.5": tp_ref, "per_model": {}}
    for name, p in probs.items():
        best = None
        for t in np.unique(p)[::-1]:
            pred = p >= t
            tp = int((pred & (y == 1)).sum())
            if tp >= tp_ref:
                best = {"threshold": float(t), "tp": tp,
                        "fp": int((pred & (y == 0)).sum()),
                        "fn": int((~pred & (y == 1)).sum())}
                break
        out["per_model"][name] = best
    return out


def run(csv_path: str):
    os.makedirs(ART, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    ds = build_prognosis_dataset(csv_path, verbose=False)
    tr, te = patient_level_split(ds, test_size=0.3, random_state=RANDOM_STATE)
    T, F = tr.values.shape[1], tr.values.shape[2]
    y_te = te.y.astype(int)
    probs = {}

    # ── GRU-D: مدلِ ذخیره‌شده (همان مدلِ جدول ۲) ──
    print("  GRU-D: بارگذاریِ مدلِ ذخیره‌شده...")
    grud = keras.saving.load_model(os.path.join(ART, "grud_model.keras"))
    d = np.load(os.path.join(ART, "grud_test_data.npz"), allow_pickle=True)
    # کنترل: test ذخیره‌شده دقیقاً همان split است
    assert np.array_equal(d["y_test"].astype(int), y_te), "y_test ذخیره‌شده با split فعلی یکی نیست!"
    assert np.array_equal(d["pid_test"].astype(str), te.pid.astype(str)), "ترتیبِ بیماران یکی نیست!"
    probs["GRU-D"] = grud.predict(d["X_test"].astype("float32"), verbose=0).ravel()

    # ── LightGBM (قطعی) ──
    print("  LightGBM: آموزش...")
    Xtr_t, cols = build_tabular_features(tr)
    Xte_t, _ = build_tabular_features(te)
    Xtr_t = pd.DataFrame(Xtr_t, columns=cols)
    Xte_t = pd.DataFrame(Xte_t, columns=cols)
    spw = float((tr.y == 0).sum() / max((tr.y == 1).sum(), 1))
    clf = make_lgbm(spw); clf.fit(Xtr_t, tr.y)
    probs["LightGBM"] = clf.predict_proba(Xte_t)[:, 1]

    # ── Transformer: [v2] مدلِ ذخیره‌شده توسط transformer_ablation.py (بدون آموزش مجدد) ──
    tpath = os.path.join(ART, "transformer_model.keras")
    if not os.path.exists(tpath):
        sys.exit("  ❌ ابتدا transformer_ablation.py را اجرا کنید (مدل Transformer ذخیره نشده).")
    print("  Transformer: بارگذاریِ مدلِ ذخیره‌شده...")
    tf_model = keras.saving.load_model(tpath)
    imp = LeakFreeImputerScaler().fit(tr.values, tr.mask)
    Xte_f = imp.transform(te.values, te.mask)
    Mte = (te.mask.sum(axis=2) > 0).astype(np.float32)
    probs["Transformer"] = tf_model.predict([Xte_f, Mte], verbose=0).ravel()

    np.savez(os.path.join(ART, "test_probs.npz"), y_test=y_te,
             pid_test=te.pid.astype(str), **{k.replace("-", "_"): v for k, v in probs.items()})

    # ── معیارها + مقایسه با JSONهای قبلی ──
    previous = {
        "LightGBM": _load_json(os.path.join(RESULTS, "lgbm_cv_results.json")),
        "GRU-D": _load_json(os.path.join(RESULTS, "grud_results.json")),
        "Transformer": _load_json(os.path.join(RESULTS, "transformer_results.json")),
    }
    results = {}
    print("\n  " + "=" * 78)
    print(f"  {'مدل':12s} {'معیار':18s} {'جدید':>8s} {'قبلی (جدول ۲)':>14s} {'اختلاف':>9s}")
    for name in ORDER:
        r = full_metrics(y_te, probs[name])
        prev = previous[name]["test"] if previous[name] else {}
        r["previous_test"] = prev
        r["max_abs_diff_vs_previous"] = (max(abs(r["metrics"][k] - prev[k]) for k in CHECK_KEYS)
                                         if prev else None)
        results[name] = r
        for k in CHECK_KEYS:
            p = prev.get(k)
            diff = f"{r['metrics'][k] - p:+.3f}" if p is not None else "—"
            ps = f"{p:.3f}" if p is not None else "—"
            print(f"  {name:12s} {k:18s} {r['metrics'][k]:>8.3f} {ps:>14s} {diff:>9s}")
        c = r["confusion"]
        print(f"  {name:12s} {'TN/FP/FN/TP':18s} {c['tn']}/{c['fp']}/{c['fn']}/{c['tp']}"
              f"   PPV={c['ppv']:.3f}")
        print("  " + "-" * 78)

    n_pos = int(y_te.sum()); n_neg = int(len(y_te) - n_pos)
    out = {"meta": {"threshold": THRESHOLD, "n_test": int(len(y_te)),
                    "n_positive": n_pos, "n_negative": n_neg,
                    "grud_source": "saved model results/artifacts/grud_model.keras (deterministic predict)",
                    "transformer_source": "saved model results/artifacts/transformer_model.keras"},
           "per_model": results,
           "paired_comparison": paired_comparison(y_te, probs),
           "matched_sensitivity": matched_sensitivity(y_te, probs)}
    with open(os.path.join(RESULTS, "confusion_consistent.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ── شکل (همان سبکِ confusion_matrices.py) ──
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, name in zip(axes, ORDER):
        draw_panel(ax, results[name]["confusion"], name, MODEL_COLOR[name])
    fig.suptitle(f"Confusion matrices on the shared test set "
                 f"(N={len(y_te)}: {n_pos} progressors, {n_neg} stable; threshold={THRESHOLD})",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig10_confusion_matrices_consistent.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    ok = results["GRU-D"]["max_abs_diff_vs_previous"]
    print(f"\n  کنترلِ GRU-D (باید ≈ 0 باشد چون همان مدل است): max|diff| = "
          f"{ok if ok is None else f'{ok:.4f}'}")
    print(f"  ✅ ذخیره شد: {RESULTS}/confusion_consistent.json , "
          f"{ART}/test_probs.npz , {FIG}/fig10_confusion_matrices_consistent.png")
    return out


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")
    run(csv)
