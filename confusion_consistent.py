"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
confusion_consistent.py: step 1: confusion matrix consistent with Table 2
==================================================================
Problem: confusion_matrices.py trains the GRU-D and Transformer models again;
because of backend non-determinism, Figure 6 came from a model that differs from
the Table 2 model.

Solution (no existing file changes):
  GRU-D        <- the same saved model results/artifacts/grud_model.keras
                 (the model of Table 2, Figure 4 and the XAI analyses) with deterministic prediction.
  LightGBM     <- deterministic; it is trained as before.
  Transformer  <- trained once; *all* metrics (Table 2 + confusion) come from this
                 single run. The model and the probabilities are saved.

Run:
    python confusion_consistent.py data\\integrated_data.csv

Outputs:
    results/confusion_consistent.json                  all metrics + comparison with the earlier JSON files
    results/artifacts/test_probs.npz                   probabilities of all three models on test
    results/artifacts/transformer_model.keras          the Transformer model (for reproduction)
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
from grud_model import GRUDCell  # noqa: F401  (registers the custom layer)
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
    """Table 2 metrics + bootstrap CI + confusion, all from one probability vector."""
    m = binary_metrics(y, prob)
    _, auc_lo, auc_hi = bootstrap_ci(y, prob, "roc_auc")
    _, ap_lo, ap_hi = bootstrap_ci(y, prob, "pr_auc")
    return {"metrics": m,
            "ci": {"roc_auc": [auc_lo, auc_hi], "pr_auc": [ap_lo, ap_hi]},
            "confusion": cm_stats(y, prob, THRESHOLD)}


def paired_comparison(y, probs, n_boot=2000, seed=42):
    """[v2] Paired bootstrap (same patients) for the ROC-AUC difference between models.
    Overlap of the marginal CIs is not a test of the difference."""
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
    """[v2] Operating-point comparison at equal sensitivity: each model's threshold is chosen so that
    it gives at least the TP count of the reference model (at threshold 0.5); then the FPs are compared.
    (Threshold 0.5 is not comparable for models with different class weighting.)"""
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

    # ── GRU-D: saved model (the Table 2 model) ──
    print("  GRU-D: loading the saved model...")
    grud = keras.saving.load_model(os.path.join(ART, "grud_model.keras"))
    d = np.load(os.path.join(ART, "grud_test_data.npz"), allow_pickle=True)
    # Check: the saved test set is exactly the same split
    assert np.array_equal(d["y_test"].astype(int), y_te), "Saved y_test does not match the current split!"
    assert np.array_equal(d["pid_test"].astype(str), te.pid.astype(str)), "Patient order does not match!"
    probs["GRU-D"] = grud.predict(d["X_test"].astype("float32"), verbose=0).ravel()

    # ── LightGBM (deterministic) ──
    print("  LightGBM: training...")
    Xtr_t, cols = build_tabular_features(tr)
    Xte_t, _ = build_tabular_features(te)
    Xtr_t = pd.DataFrame(Xtr_t, columns=cols)
    Xte_t = pd.DataFrame(Xte_t, columns=cols)
    spw = float((tr.y == 0).sum() / max((tr.y == 1).sum(), 1))
    clf = make_lgbm(spw); clf.fit(Xtr_t, tr.y)
    probs["LightGBM"] = clf.predict_proba(Xte_t)[:, 1]

    # ── Transformer: [v2] model saved by transformer_ablation.py (no retraining) ──
    tpath = os.path.join(ART, "transformer_model.keras")
    if not os.path.exists(tpath):
        sys.exit("  ❌ Run transformer_ablation.py first (the Transformer model is not saved).")
    print("  Transformer: loading the saved model...")
    tf_model = keras.saving.load_model(tpath)
    imp = LeakFreeImputerScaler().fit(tr.values, tr.mask)
    Xte_f = imp.transform(te.values, te.mask)
    Mte = (te.mask.sum(axis=2) > 0).astype(np.float32)
    probs["Transformer"] = tf_model.predict([Xte_f, Mte], verbose=0).ravel()

    np.savez(os.path.join(ART, "test_probs.npz"), y_test=y_te,
             pid_test=te.pid.astype(str), **{k.replace("-", "_"): v for k, v in probs.items()})

    # ── Metrics + comparison with the earlier JSON files ──
    previous = {
        "LightGBM": _load_json(os.path.join(RESULTS, "lgbm_cv_results.json")),
        "GRU-D": _load_json(os.path.join(RESULTS, "grud_results.json")),
        "Transformer": _load_json(os.path.join(RESULTS, "transformer_results.json")),
    }
    results = {}
    print("\n  " + "=" * 78)
    print(f"  {'Model':12s} {'Metric':18s} {'New':>8s} {'Old (Table 2)':>14s} {'Diff':>9s}")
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

    # ── Figure (same style as confusion_matrices.py) ──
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
    print(f"\n  GRU-D check (must be ≈ 0 because it is the same model): max|diff| = "
          f"{ok if ok is None else f'{ok:.4f}'}")
    print(f"  ✅ Saved: {RESULTS}/confusion_consistent.json , "
          f"{ART}/test_probs.npz , {FIG}/fig10_confusion_matrices_consistent.png")
    return out


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")
    run(csv)
