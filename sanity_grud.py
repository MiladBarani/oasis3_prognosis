"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
sanity_grud.py — File 6/N
==================================================================
Sanity check of the XAI methods (Adebayo et al., 2018) for GRU-D.

Principle: a *valid* explanation method must depend on the model weights. If we
randomize the model weights and the explanation stays almost the same, the method does not
really explain the model (like an edge detector that only looks at the input) and it must be rejected.

Two tests:
  1. Model parameter randomization (full):
     the trained model against a fully random model (same architecture, random
     weights). For each method, we measure the similarity of the explanations.
     Low similarity = the method *passes* (it depends on the model).
  2. Cascading randomization (layer by layer):
     from the output head downward, we randomize the layers step by step;
     the more we randomize, the more the explanation should change.

Correct formulation (as in your V3 version): similarity = mean Spearman between
the explanation of the original model and that of the randomized model, over patients. *Lower is better.*

Input: results/artifacts/grud_model.keras , grud_test_data.npz
Output: results/xai/sanity.json
"""

from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np
import keras
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from grud_model import (  # noqa: F401  (registration + architecture + training)
    GRUDCell, build_model, fit_obs_standardizer, make_grud_inputs, train_one,
    RANDOM_STATE,
)
from oasis_prognosis_data import build_prognosis_dataset, patient_level_split
from xai_grud import (
    load_assets, predict_prob, METHODS,
    saliency, smoothgrad, grad_input, integrated_gradients, occlusion,
    observed_features, spearman_row,
)

XAI_DIR = os.path.join("results", "xai")


def all_methods(model, X, F) -> Dict[str, np.ndarray]:
    return {
        "saliency": saliency(model, X, F),
        "smoothgrad": smoothgrad(model, X, F),
        "grad_input": grad_input(model, X, F),
        "integrated_gradients": integrated_gradients(model, X, F),
        "occlusion": occlusion(model, X, F),
    }


def mean_similarity(a: np.ndarray, b: np.ndarray, obs=None) -> float:
    """Mean Spearman between two sets of explanations (one row per patient).

    [v2] With obs (output of observed_features), only the observed features of each patient are
    compared, so that shared structural zeros do not raise the similarity artificially.
    """
    rhos = []
    for i in range(a.shape[0]):
        r = spearman_row(a[i], b[i], None if obs is None else obs[i])
        if not np.isnan(r):
            rhos.append(r)
    return float(np.mean(rhos)) if rhos else float("nan")


def randomized_like(model, T, F, seed=0) -> keras.Model:
    """A model with the same architecture and fresh random weights."""
    keras.utils.set_random_seed(seed)
    return build_model(T, F)


def verdict(sim: float) -> str:
    if np.isnan(sim):
        return "?"
    if sim < 0.30:
        return "PASS (strong)"
    if sim < 0.60:
        return "WEAK"
    return "FAIL"


def run(csv_path: str = os.path.join("data", "integrated_data_rebuilt.csv")):
    os.makedirs(XAI_DIR, exist_ok=True)
    model, X, y, pid, feats, F = load_assets()
    T = X.shape[1]
    print(f"  test: {X.shape}  features: {F}")

    # Explanations of the trained model
    print("\n  Explanations of the trained model...")
    orig = all_methods(model, X, F)
    obs = observed_features(X, F)
    auc_trained = roc_auc_score(y, predict_prob(model, X))

    # ── Test 1: full randomization (mean over several seeds) ──
    # Why several seeds: a single random model may by chance give an AUC far from 0.5 and make the test
    # unstable. Averaging over several independent random weight sets makes the similarity stable,
    # and the reported random AUC is closer to the expected value (~0.5) and
    # easier to defend.
    print("\n── Test 1: Model parameter randomization (full, mean over several seeds) ──")
    RAND_SEEDS = [123, 321, 777, 999, 2024]
    auc_rands = []
    sim_accum = {m: [] for m in METHODS}
    for s in RAND_SEEDS:
        rand = randomized_like(model, T, F, seed=s)
        auc_rands.append(roc_auc_score(y, predict_prob(rand, X)))
        rand_attr = all_methods(rand, X, F)
        for m in METHODS:
            sim_accum[m].append(mean_similarity(orig[m], rand_attr[m], obs))
    auc_rand = float(np.mean(auc_rands))
    auc_rand_std = float(np.std(auc_rands))
    print(f"    AUC of the trained model: {auc_trained:.3f}   |   "
          f"AUC of the random model (mean of {len(RAND_SEEDS)} seeds): "
          f"{auc_rand:.3f} ± {auc_rand_std:.3f}")
    # [v2] The mean AUC cancels deviations on both sides of 0.5 (for example 0.264 and 0.634);
    # because the attributions are absolute values, an inverted model is also "informative" → |AUC−0.5| is reported.
    auc_absdev = float(np.mean(np.abs(np.array(auc_rands) - 0.5)))
    print(f"    AUC of each seed: {[round(a, 3) for a in auc_rands]}   mean |AUC−0.5| = {auc_absdev:.3f}")
    print(f"    (the random AUC must be close to 0.5 for the test to be valid)\n")

    full_results = {}
    full_results_std = {}
    print(f"    {'Method':22s} {'Similarity(orig↔random)':>22s}   Verdict")
    for m in METHODS:
        sim = float(np.mean(sim_accum[m]))
        sd = float(np.std(sim_accum[m]))
        full_results[m] = sim
        full_results_std[m] = sd
        print(f"    {m:22s} {sim:>14.3f} ± {sd:.3f}     {verdict(sim)}")

    # ── Test 2: cascading (stepwise randomization of the top layers) ──
    print("\n── Test 2: Cascading randomization (from the output head downward) ──")
    # Order of the layers that have weights, from output to input
    weighted = [l for l in model.layers if l.get_weights()]
    cascade_layers = list(reversed(weighted))
    casc = keras.models.clone_model(model)
    casc.set_weights(model.get_weights())
    cascade_results = {m: [] for m in METHODS}
    stage_names = []
    # [v2] Real re-initialization: the weights of each layer are copied from a fresh model with the same architecture (with
    # the layer's own initializers); before, they were replaced with N(0, 0.1).
    fresh = randomized_like(model, T, F, seed=7)
    for li, layer in enumerate(cascade_layers):
        idx = model.layers.index(layer)
        target = casc.layers[idx]
        target.set_weights(fresh.layers[idx].get_weights())
        stage_names.append(layer.name)
        attr_c = all_methods(casc, X, F)
        for m in METHODS:
            cascade_results[m].append(mean_similarity(orig[m], attr_c[m], obs))
    print(f"    Stages (cumulative): {stage_names}")
    for m in METHODS:
        seq = " → ".join(f"{v:.2f}" for v in cascade_results[m])
        print(f"    {m:22s}: {seq}")
    print("    (expected: with more randomization, the similarity should decrease)")

    # ── Test 3: data randomization (training on permuted labels) ──
    # As in your V3 method (Test 8): a model that has really learned "nothing", but is trained.
    print("\n── Test 3: Data randomization (model trained on permuted labels) ──")
    ds = build_prognosis_dataset(csv_path, verbose=False)
    tr, te = patient_level_split(ds, test_size=0.3, random_state=RANDOM_STATE)
    mean, std = fit_obs_standardizer(tr.values, tr.mask)
    Xtr_full = make_grud_inputs(tr.values, tr.mask, tr.delta, mean, std)
    rng = np.random.default_rng(42)
    y_perm = rng.permutation(tr.y)
    print("    Training the model on permuted labels...")
    # [v2] Seed different from the original model (before, the same seed=42 → same initialization), and training
    # with a fixed number of epochs without early stopping on the random labels (as in Adebayo et al.)
    perm_model = train_one(Xtr_full, y_perm, T, F, seed=RANDOM_STATE + 1000,
                           fixed_epochs=60)
    auc_perm = roc_auc_score(y, predict_prob(perm_model, X))   # on the real test labels
    print(f"    AUC of the permuted model on the real labels: {auc_perm:.3f} "
          f"(must be close to 0.5 → it has learned nothing)")
    perm_attr = all_methods(perm_model, X, F)

    data_results = {}
    print(f"\n    {'Method':22s} {'Similarity(orig↔permute)':>20s}   Verdict")
    for m in METHODS:
        sim = mean_similarity(orig[m], perm_attr[m], obs)
        data_results[m] = sim
        print(f"    {m:22s} {sim:>18.3f}     {verdict(sim)}")
    print("    (low similarity = the method is sensitive to the label/model → valid)")

    out = {
        "auc_trained": float(auc_trained),
        "auc_randomized": float(auc_rand),
        "auc_randomized_std": float(auc_rand_std),
        "auc_randomized_seeds": [float(a) for a in auc_rands],
        "auc_randomized_mean_abs_dev_from_0.5": auc_absdev,
        "auc_permuted_label": float(auc_perm),
        "full_randomization_similarity": full_results,
        "full_randomization_similarity_std": full_results_std,
        "full_randomization_verdict": {m: verdict(full_results[m]) for m in METHODS},
        "data_randomization_similarity": data_results,
        "data_randomization_verdict": {m: verdict(data_results[m]) for m in METHODS},
        "cascading_stages": stage_names,
        "cascading_similarity": cascade_results,
        "note": ("Lower similarity = more valid method (it depends on the model/label). "
                 "Test 1 is averaged over several seeds so that it is stable and valid."),
    }
    with open(os.path.join(XAI_DIR, "sanity.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ Saved: {XAI_DIR}/sanity.json")
    return out


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")
    run(csv)