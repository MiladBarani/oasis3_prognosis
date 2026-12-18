"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
triax_multiseed.py: step 3: Axis 2 and Axis 3 over several seeds
==================================================================
For each seed, exactly as in multi_seed_experiment.py:
    split (patient_level_split, test_size=0.3, random_state=seed)
    → standardization only on train → GRU-D training (train_one, seed=seed)
Then on the test set of the same seed:
    Axis 2 (sanity):       randomized_like + all_methods from sanity_grud.py
                           (the same 5 randomization seeds: 123, 321, 777, 999, 2024)
    Axis 3 (faithfulness): deletion_aopc, insertion_aopc, comprehensiveness,
                           sufficiency from faithfulness_grud.py (k = round(0.2·F) = 4)
    → S_m = Del + Ins + Compr − Suff ,  ρ(π_san, π_faith) ,  family-level reversal

No existing file changes.

Safety:
  - The result is saved after each seed; a new run skips the finished seeds.
  - The ROC-AUC of each seed (MC-dropout mean, as in multi_seed_experiment) is compared with
    results/multiseed_summary.json.
  - Seed 42 is the same split/training as the representative model of the paper; it is compared with sanity.json and
    faithfulness.json (because of backend non-determinism,
    we do not expect exact equality).

Run (in the project root, next to xai_grud.py):
    python triax_multiseed.py data\\integrated_data.csv 5

Output: results/xai/triax_multiseed.json
"""

from __future__ import annotations

import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")

from oasis_prognosis_data import build_prognosis_dataset, patient_level_split
from grud_model import fit_obs_standardizer, make_grud_inputs, train_one
from xai_grud import METHODS, predict_prob, mc_dropout, observed_features
from sanity_grud import randomized_like, all_methods, mean_similarity
from faithfulness_grud import (deletion_aopc, insertion_aopc, comprehensiveness,
                               sufficiency, TOPK_FRAC)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
XAI_DIR = os.path.join(RESULTS_DIR, "xai")
OUT_PATH = os.path.join(XAI_DIR, "triax_multiseed.json")
BASE_SEED = 42                                  # same as multi_seed_experiment.py
RAND_SEEDS = [123, 321, 777, 999, 2024]         # same as sanity_grud.py
PURE_GRADIENT = ("saliency", "smoothgrad")
INPUT_WEIGHTED = ("grad_input", "integrated_gradients")


def discordance(sim, S):
    r_san = rankdata([sim[m] for m in METHODS])
    r_faith = rankdata([-S[m] for m in METHODS])
    return float(spearmanr(r_san, r_faith).correlation)


def family_reversal(sim, S):
    faith = all(S[a] > S[b] for a in INPUT_WEIGHTED for b in PURE_GRADIENT)
    sanity = all(sim[a] > sim[b] for a in INPUT_WEIGHTED for b in PURE_GRADIENT)
    return bool(faith and sanity)


def order(d, descending):
    return sorted(METHODS, key=lambda m: -d[m] if descending else d[m])


def one_seed(ds, seed):
    t0 = time.time()
    tr, te = patient_level_split(ds, test_size=0.3, random_state=seed)
    T, F = tr.values.shape[1], tr.values.shape[2]
    mean, std = fit_obs_standardizer(tr.values, tr.mask)
    Xtr = make_grud_inputs(tr.values, tr.mask, tr.delta, mean, std)
    Xte = make_grud_inputs(te.values, te.mask, te.delta, mean, std)
    y = te.y.astype(int)
    k = max(1, int(round(TOPK_FRAC * F)))

    print("    Training GRU-D...")
    model = train_one(Xtr, tr.y, T, F, seed=seed)
    auc_det = float(roc_auc_score(y, predict_prob(model, Xte)))
    auc_mc = float(roc_auc_score(y, mc_dropout(model, Xte, n=50, seed=seed)["mean"]))

    print("    Explanations of the original model...")
    orig = all_methods(model, Xte, F)
    p_full = predict_prob(model, Xte)
    obs = observed_features(Xte, F)      # [v2]

    print("    Axis 2 (5 random models)...")
    acc = {m: [] for m in METHODS}
    for s in RAND_SEEDS:
        rand = randomized_like(model, T, F, seed=s)
        rand_attr = all_methods(rand, Xte, F)
        for m in METHODS:
            acc[m].append(mean_similarity(orig[m], rand_attr[m], obs))
    sim = {m: float(np.mean(acc[m])) for m in METHODS}

    print("    Axis 3 (faithfulness)...")
    S, parts = {}, {}
    for m in METHODS:
        o = np.argsort(-orig[m], axis=1)
        d = deletion_aopc(model, Xte, F, o, p_full)
        ins = insertion_aopc(model, Xte, F, o, p_full)
        comp = comprehensiveness(model, Xte, F, o, p_full, k)
        suff = sufficiency(model, Xte, F, o, p_full, k)
        parts[m] = {"deletion_aopc": d, "insertion_aopc": ins,
                    "comprehensiveness": comp, "sufficiency": suff}
        S[m] = d + ins + comp - suff

    return {"seed": seed, "k": k, "roc_auc_deterministic": auc_det, "roc_auc_mc": auc_mc,
            "sim_m": sim, "S_m": S, "faithfulness_parts": parts,
            "rho": discordance(sim, S), "family_reversal": family_reversal(sim, S),
            "pi_san": order(sim, False), "pi_faith": order(S, True),
            "minutes": round((time.time() - t0) / 60, 1)}


def aggregate(rows):
    rhos = np.array([r["rho"] for r in rows]); K = len(rows)
    ref_san, ref_faith = rows[0]["pi_san"], rows[0]["pi_faith"]
    per_method = {m: {"sim_mean": float(np.mean([r["sim_m"][m] for r in rows])),
                      "sim_sd": float(np.std([r["sim_m"][m] for r in rows], ddof=1)) if K > 1 else 0.0,
                      "S_mean": float(np.mean([r["S_m"][m] for r in rows])),
                      "S_sd": float(np.std([r["S_m"][m] for r in rows], ddof=1)) if K > 1 else 0.0}
                  for m in METHODS}
    sim_bar = {m: per_method[m]["sim_mean"] for m in METHODS}
    S_bar = {m: per_method[m]["S_mean"] for m in METHODS}
    return {"K": K, "seeds": [r["seed"] for r in rows],
            "rho_values": rhos.tolist(),
            "rho_mean": float(rhos.mean()),
            "rho_sd": float(rhos.std(ddof=1)) if K > 1 else 0.0,
            "rho_min": float(rhos.min()), "rho_max": float(rhos.max()),
            "frac_rho_negative": float((rhos < 0).mean()),
            "frac_family_reversal": float(np.mean([r["family_reversal"] for r in rows])),
            "per_method": per_method,
            "rho_of_seed_means": discordance(sim_bar, S_bar),
            "family_reversal_of_seed_means": family_reversal(sim_bar, S_bar),
            "pi_san_of_seed_means": order(sim_bar, False),
            "pi_faith_of_seed_means": order(S_bar, True)}


def load_json(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def run(csv_path, K):
    os.makedirs(XAI_DIR, exist_ok=True)
    print(f"  Project folder : {BASE_DIR}")
    print(f"  Output         : {OUT_PATH}")
    seeds = [BASE_SEED + s for s in range(K)]

    state = load_json(OUT_PATH) or {"per_seed": []}
    done = {r["seed"] for r in state["per_seed"]}
    if done:
        print(f"  Continuing the earlier run: finished seeds: {sorted(done)}")

    ds = build_prognosis_dataset(csv_path, verbose=False)
    ms = load_json(os.path.join(RESULTS_DIR, "multiseed_summary.json"))
    # [v2] Matching by seed number (not by position in the list)
    ms_auc = ({r.get("seed", BASE_SEED + i): r["roc_auc"] for i, r in enumerate(ms["per_seed"])}
              if ms else {})

    for s in seeds:
        if s in done:
            continue
        print(f"\n── seed {s} ({seeds.index(s) + 1}/{K}) ──")
        r = one_seed(ds, s)
        r["roc_auc_mc_in_multiseed_summary"] = ms_auc.get(s)
        state["per_seed"].append(r)
        state["per_seed"].sort(key=lambda x: x["seed"])
        # [v2] Only the seeds requested in this run are aggregated
        state["aggregate"] = aggregate([x for x in state["per_seed"] if x["seed"] in seeds])
        json.dump(state, open(OUT_PATH, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        ref = ms_auc.get(s)
        ref_s = f"{ref:.3f}" if ref is not None else "—"
        print(f"    ρ={r['rho']:+.2f}  family={r['family_reversal']}  "
              f"AUC(MC)={r['roc_auc_mc']:.3f} (multiseed_summary: {ref_s})  [{r['minutes']} min]")

    # ── Check of seed 42 against the representative model of the paper ──
    san = load_json(os.path.join(XAI_DIR, "sanity.json"))
    fai = load_json(os.path.join(XAI_DIR, "faithfulness.json"))
    r42 = next((r for r in state["per_seed"] if r["seed"] == 42), None)
    if r42 and san and fai:
        pm = fai["per_method"]
        d_sim = max(abs(r42["sim_m"][m] - san["full_randomization_similarity"][m]) for m in METHODS)
        d_S = max(abs(r42["S_m"][m] - (pm[m]["deletion_aopc"] + pm[m]["insertion_aopc"]
                                       + pm[m]["comprehensiveness"] - pm[m]["sufficiency"]))
                  for m in METHODS)
        state["check_seed42_vs_representative"] = {"max_abs_diff_sim": d_sim, "max_abs_diff_S": d_S}
        json.dump(state, open(OUT_PATH, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    if not state["per_seed"]:
        sys.exit("  ❌ No seed was run.")
    a = state["aggregate"]
    print("\n  " + "=" * 64)
    print(f"  Summary of {a['K']} seeds")
    print(f"    ρ of each seed      : {[round(v, 2) for v in a['rho_values']]}")
    print(f"    ρ mean ± SD         : {a['rho_mean']:+.2f} ± {a['rho_sd']:.2f}   (range {a['rho_min']:+.2f} to {a['rho_max']:+.2f})")
    print(f"    ρ<0 in              : {a['frac_rho_negative']:.0%} of seeds")
    print(f"    family-level reversal : {a['frac_family_reversal']:.0%} of seeds")
    print(f"    ρ on the seed means : {a['rho_of_seed_means']:+.2f}")
    print(f"    π_san  (mean): {' < '.join(a['pi_san_of_seed_means'])}")
    print(f"    π_faith(mean): {' > '.join(a['pi_faith_of_seed_means'])}")
    print(f"\n    {'Method':22s} {'sim (mean±SD)':>16s} {'S (mean±SD)':>16s}")
    for m in METHODS:
        p = a["per_method"][m]
        print(f"    {m:22s} {p['sim_mean']:.3f} ± {p['sim_sd']:.3f}   {p['S_mean']:.3f} ± {p['S_sd']:.3f}")
    c = state.get("check_seed42_vs_representative")
    if c:
        print(f"\n  Check of seed 42 against the representative model of the paper: "
              f"max|Δsim|={c['max_abs_diff_sim']:.3f}  max|ΔS|={c['max_abs_diff_S']:.3f}")
    print(f"\n  ✅ Saved: {OUT_PATH}")


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 20   # [v2] default 20, as in the paper
    run(csv, K)
