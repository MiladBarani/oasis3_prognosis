"""
Release v2.3 (2026-10-26) | this file last changed in v2.3
structural_zero_effect.py — File 19/N  [v2.3, standalone, no retraining]
==================================================================
Review item 7: one place for the effect of never-observed features
(structural zeros) on the rank-based audit metrics.

On the saved representative GRU-D model of a design (no training), it
computes, with and without the restriction to each patient's observed
features:
  1. mean pairwise cross-method agreement (Axis 1),
  2. weight-randomization sanity similarity of each method (Axis 2),
     averaged over the same R = 5 re-initializations as sanity_grud.py
     (seeds 123, 321, 777, 999, 2024).

The functions are the existing ones (all_methods, randomized_like,
spearman_row, pairwise_agreement, observed_features). The restriction is
switched per call (observed_only=True/False), so no environment variable is
needed. The observed-only values must reproduce the locked sanity.json and
hypothesis.json; the check is stored in the output.

Input : <results>/artifacts/grud_model.keras, grud_test_data.npz  (read only)
        <results>/xai/sanity.json, hypothesis.json                (checks only)
Output: <results>/xai/structural_zero_effect.json                 (new; never overwritten)

Run:   python structural_zero_effect.py results results_landmark
"""

from __future__ import annotations

import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

import xai_grud
from xai_grud import METHODS, observed_features, spearman_row, pairwise_agreement, predict_prob
from sanity_grud import all_methods, randomized_like

RAND_SEEDS = [123, 321, 777, 999, 2024]          # same as sanity_grud.py


def mean_sim(a, b, obs, observed_only):
    rhos = [spearman_row(a[i], b[i], obs[i], observed_only) for i in range(a.shape[0])]
    rhos = [r for r in rhos if not np.isnan(r)]
    return float(np.mean(rhos)), len(rhos)


def run(res):
    t0 = time.time()
    dst = os.path.join(res, "xai", "structural_zero_effect.json")
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists; refusing to overwrite")
    with open(os.path.join(res, "xai", "sanity.json"), encoding="utf-8") as f:
        locked_sanity = json.load(f)
    with open(os.path.join(res, "xai", "hypothesis.json"), encoding="utf-8") as f:
        locked_hyp = json.load(f)

    xai_grud.ART_DIR = os.path.join(res, "artifacts")        # load_assets reads this
    model, X, y, pid, feats, F = xai_grud.load_assets()
    T = X.shape[1]
    obs = observed_features(X, F)
    n_never = float((~obs).sum(axis=1).mean())
    print(f"\n== {res}: test {X.shape}, never-observed features per patient {n_never:.2f}")

    orig = all_methods(model, X, F)
    agr = {}
    for key, flag in (("observed", True), ("all", False)):
        pp = pairwise_agreement(orig, obs, observed_only=flag)
        agr[key] = {"mean": float(np.nanmean(pp)), "n_patients": int(np.sum(~np.isnan(pp)))}
    print(f"  agreement observed {agr['observed']['mean']:.3f}  all {agr['all']['mean']:.3f}")

    sims = {"observed": {m: [] for m in METHODS}, "all": {m: [] for m in METHODS}}
    n_pat = {"observed": None, "all": None}
    aucs = []
    for s in RAND_SEEDS:
        rand = randomized_like(model, T, F, seed=s)
        from sklearn.metrics import roc_auc_score
        aucs.append(float(roc_auc_score(y, predict_prob(rand, X))))
        ra = all_methods(rand, X, F)
        for key, flag in (("observed", True), ("all", False)):
            for m in METHODS:
                v, n = mean_sim(orig[m], ra[m], obs, flag)
                sims[key][m].append(v)
                n_pat[key] = n
        print(f"  re-init seed {s} done ({time.time() - t0:.0f} s)")

    sanity = {}
    for m in METHODS:
        o = float(np.mean(sims["observed"][m])); a = float(np.mean(sims["all"][m]))
        sanity[m] = {"observed": o, "observed_sd": float(np.std(sims["observed"][m])),
                     "all": a, "all_sd": float(np.std(sims["all"][m])), "difference": a - o}

    checks = {
        "agreement_observed_vs_locked": agr["observed"]["mean"] - locked_hyp["mean_pairwise_agreement"],
        "agreement_all_vs_locked": agr["all"]["mean"] - locked_hyp["mean_pairwise_agreement_all_features"],
        "max_abs_diff_sim_observed_vs_locked": max(
            abs(sanity[m]["observed"] - locked_sanity["full_randomization_similarity"][m]) for m in METHODS),
        "max_abs_diff_auc_randomized_vs_locked": max(
            abs(a - b) for a, b in zip(aucs, locked_sanity["auc_randomized_seeds"])),
    }
    agr["difference"] = agr["all"]["mean"] - agr["observed"]["mean"]
    out = {"design_results_dir": res.replace(os.sep, "/"),
           "model": "representative GRU-D (seed 42), loaded from artifacts; no retraining",
           "n_test": int(X.shape[0]), "n_features": F,
           "mean_never_observed_features_per_patient": n_never,
           "agreement": agr,
           "sanity_weight_randomization": sanity,
           "n_patients_in_similarity": n_pat,
           "rand_seeds": RAND_SEEDS, "auc_randomized_seeds": aucs,
           "checks_against_locked_files": checks,
           "minutes": round((time.time() - t0) / 60, 1)}
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"  {'method':22s} {'observed':>9s} {'all':>8s} {'diff':>7s}")
    for m in METHODS:
        s = sanity[m]
        print(f"  {m:22s} {s['observed']:>+9.3f} {s['all']:>+8.3f} {s['difference']:>+7.3f}")
    print(f"  checks: {checks}")
    print(f"  saved: {dst}  ({out['minutes']} min)")


if __name__ == "__main__":
    for res_dir in (sys.argv[1:] or ["results", "results_landmark"]):
        run(res_dir)
