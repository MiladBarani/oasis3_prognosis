"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
treeshap_lgbm.py — File 9/N
==================================================================
TreeSHAP on LightGBM (the best model) + cross-model comparison with GRU-D.

Two aims:
  1. An exact, native XAI for LightGBM (TreeSHAP is exact, not approximate).
  2. Cross-model agreement: do the best model (GBM) and the deep model (GRU-D) agree on
     the most important features? This is a model-based convergence validation.

Feature mapping: LightGBM works on 4 statistics of each feature (last/mean/slope/missrate);
for the comparison with GRU-D, we sum the |SHAP| of these 4 statistics to
get a feature-level importance (22 dimensions), comparable with GRU-D.

Input: data/integrated_data.csv  and  results/xai/per_patient_xai.json (file 5)
Output: results/xai/treeshap_lgbm.json , treeshap_feature_importance.csv
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from oasis_prognosis_data import build_prognosis_dataset, patient_level_split
from lgbm_baseline import build_tabular_features, make_lgbm, RANDOM_STATE

XAI_DIR = os.path.join("results", "xai")


def base_feature_of(col: str) -> str:
    """'FAQ_Score__last' → 'FAQ_Score' ; '__seqlen' → '__seqlen'."""
    return col.rsplit("__", 1)[0] if "__" in col and not col.startswith("__") else col


def run(csv_path: str):
    os.makedirs(XAI_DIR, exist_ok=True)
    import shap

    ds = build_prognosis_dataset(csv_path, verbose=False)
    tr, te = patient_level_split(ds, test_size=0.3, random_state=RANDOM_STATE)
    X_tr, cols = build_tabular_features(tr)
    X_te, _ = build_tabular_features(te)
    X_tr = pd.DataFrame(X_tr, columns=cols)
    X_te = pd.DataFrame(X_te, columns=cols)

    spw = float((tr.y == 0).sum() / max((tr.y == 1).sum(), 1))
    clf = make_lgbm(spw)
    clf.fit(X_tr, tr.y)
    print(f"  LightGBM trained on {len(tr.y)} patients, {X_tr.shape[1]} aggregated features.")

    # ── TreeSHAP on test ──
    print("  Computing TreeSHAP...")
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_te)
    if isinstance(sv, list):          # some versions return a list
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # (N, F, classes)
        sv = sv[:, :, -1]
    mean_abs = np.abs(sv).mean(axis=0)        # (89,)

    # ── Mapping 89 columns → 22 base features ──
    # [v2] Note: the importance of each feature = the "sum" of mean|SHAP| over the four columns (last/mean/slope/missrate),
    # in log-odds units, not the "mean |SHAP|" of one column. A version without missrate is also built because
    # the GRU-D attributions are only on the value channels (a fairer comparison).
    base_imp = defaultdict(float)
    base_imp_values = defaultdict(float)
    for c, v in zip(cols, mean_abs):
        base_imp[base_feature_of(c)] += float(v)
        if not c.endswith("__missrate"):
            base_imp_values[base_feature_of(c)] += float(v)

    feat_names = ds.feature_names
    lgbm_vec = np.array([base_imp.get(f, 0.0) for f in feat_names])  # (22,)
    lgbm_vec_values = np.array([base_imp_values.get(f, 0.0) for f in feat_names])
    per_column = {c: float(v) for c, v in zip(cols, mean_abs)}

    # Sorted table
    imp_df = pd.DataFrame({"feature": feat_names, "treeshap_importance": lgbm_vec}
                          ).sort_values("treeshap_importance", ascending=False)
    imp_df.to_csv(os.path.join(XAI_DIR, "treeshap_feature_importance.csv"), index=False)
    print("\n  Top-8 features (TreeSHAP, feature level):")
    for _, r in imp_df.head(8).iterrows():
        print(f"    {r['feature']:16s}: {r['treeshap_importance']:.4f}")

    # ── Cross-model comparison with GRU-D ──
    cross = {}
    xai_path = os.path.join(XAI_DIR, "per_patient_xai.json")
    if os.path.exists(xai_path):
        with open(xai_path, encoding="utf-8") as f:
            gx = json.load(f)
        methods = gx["methods"]
        gfeats = gx["feature_names"]
        # Mean attribution of each method over patients → (22,)
        grud_imp = {m: np.zeros(len(gfeats)) for m in methods}
        for p in gx["patients"]:
            for m in methods:
                grud_imp[m] += np.array(p["attributions"][m])
        for m in methods:
            grud_imp[m] /= len(gx["patients"])

        # Align the feature order
        idx = [gfeats.index(f) for f in feat_names]
        print("\n  Cross-model agreement (Spearman): TreeSHAP(LightGBM) ↔ each GRU-D method")
        for m in methods:
            r, p = spearmanr(lgbm_vec, grud_imp[m][idx])
            r2, p2 = spearmanr(lgbm_vec_values, grud_imp[m][idx])
            cross[m] = {"rho": float(r), "p": float(p),
                        "rho_without_missrate": float(r2), "p_without_missrate": float(p2)}
            print(f"    {m:22s}: ρ={r:+.3f}  (p={p:.3g})   without missrate: ρ={r2:+.3f} (p={p2:.3g})")
    else:
        print("\n  (per_patient_xai.json not found: run file 5 first "
              "to do the cross-model comparison.)")

    out = {
        "top_features": imp_df.head(10).to_dict(orient="records"),
        "treeshap_importance": {f: float(v) for f, v in zip(feat_names, lgbm_vec)},
        "treeshap_importance_without_missrate": {f: float(v) for f, v in zip(feat_names, lgbm_vec_values)},
        "treeshap_per_column_mean_abs": per_column,
        "units": "sum over last/mean/slope/missrate of per-column mean|SHAP| (log-odds)",
        "cross_model_agreement_with_grud": cross,
    }
    with open(os.path.join(XAI_DIR, "treeshap_lgbm.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ Saved: {XAI_DIR}/treeshap_lgbm.json , treeshap_feature_importance.csv")
    return out


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")
    run(csv)
