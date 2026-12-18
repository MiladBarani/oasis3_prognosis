"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
grud_model.py — File 3/N
==================================================================
Main deep model: GRU-D (Che et al., 2018) for "progression to dementia".

Why GRU-D and not a plain LSTM:
  GRU-D puts three properties of these data directly into the model architecture:
    - missingness (mask)               → no artificial imputation
    - irregular time gaps (delta)      → time decay toward the mean
    - temporal memory                  → recurrence
  None of these exists in a standard BiLSTM.

Mechanics of each step (in short):
  [v2] The decay parameters are initialized with small positive values (the earlier version used zero and they did not train).
  γ_x = exp(-relu(w_dx·δ + b_dx))         input decay (per-feature)
  γ_h = exp(-relu(δ·W_dh + b_dh))         hidden-state decay
  x_last = m·x + (1-m)·x_last_prev        last observed value
  x_hat  = m·x + (1-m)·(γ_x·x_last + (1-γ_x)·x_mean)   reconstructed input
  h_dec  = γ_h · h_prev                   decayed hidden state
  Then a standard GRU update with the input [x_hat, m].

Leakage notes:
  - Standardization (mean/std) only on the *observed train* values.
  - Because the data are standardized, x_mean (the decay target) is zero.
  - δ is converted to years so that the decay trains stably.

This file uses:
  - oasis_prognosis_data.py (file 1) for the data
  - lgbm_baseline.py (file 2) for the metrics and the bootstrap
All three must be together in the project root.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from sklearn.model_selection import StratifiedKFold

from oasis_prognosis_data import build_prognosis_dataset, patient_level_split
from lgbm_baseline import binary_metrics, bootstrap_ci

RANDOM_STATE = 42
RESULTS_DIR = "results"
ARTIFACT_DIR = os.path.join(RESULTS_DIR, "artifacts")
DAYS_PER_YEAR = 365.25


def set_seeds(seed: int = RANDOM_STATE):
    # [v2] In Keras 3, initializers and Dropout take their seed from the Python random module;
    # np.random.seed + tf.random.set_seed did not control it → runs were not reproducible.
    # keras.utils.set_random_seed sets all three (random, numpy, tf/keras).
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# ==================================================================
# Leakage-free standardization on the observed train values
# ==================================================================

def fit_obs_standardizer(values: np.ndarray, mask: np.ndarray
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """mean/std of each feature only from the mask==1 cells in train."""
    F = values.shape[2]
    flat_v = values.reshape(-1, F)
    flat_m = mask.reshape(-1, F).astype(bool)
    mean = np.zeros(F); std = np.ones(F)
    for f in range(F):
        obs = flat_v[flat_m[:, f], f]
        obs = obs[~np.isnan(obs)]
        if obs.size > 0:
            mean[f] = obs.mean()
            std[f] = obs.std() + 1e-8
    return mean.astype(np.float32), std.astype(np.float32)


def make_grud_inputs(values, mask, delta, mean, std) -> np.ndarray:
    """Build the tensor (N,T,3F): [x_std_filled, mask, delta_years]."""
    x = (np.nan_to_num(values, nan=0.0) - mean) / std
    x = x * mask                              # missing cells → 0
    d = delta / DAYS_PER_YEAR                 # days → years
    return np.concatenate([x.astype(np.float32),
                           mask.astype(np.float32),
                           d.astype(np.float32)], axis=-1)


# ==================================================================
# GRU-D cell
# ==================================================================

@keras.saving.register_keras_serializable(package="grud")
class GRUDCell(layers.Layer):
    def __init__(self, units, n_features, **kw):
        super().__init__(**kw)
        self.units = int(units)
        self.F = int(n_features)
        self.state_size = [self.units, self.F]   # [h, x_last]
        self.output_size = self.units

    def build(self, input_shape):
        F, U = self.F, self.units
        in_dim = 2 * F  # [x_hat, m]
        gi = "glorot_uniform"
        self.Wz = self.add_weight((in_dim, U), gi, name="Wz")
        self.Wr = self.add_weight((in_dim, U), gi, name="Wr")
        self.Wh = self.add_weight((in_dim, U), gi, name="Wh")
        self.Uz = self.add_weight((U, U), "orthogonal", name="Uz")
        self.Ur = self.add_weight((U, U), "orthogonal", name="Ur")
        self.Uh = self.add_weight((U, U), "orthogonal", name="Uh")
        self.bz = self.add_weight((U,), "zeros", name="bz")
        self.br = self.add_weight((U,), "zeros", name="br")
        self.bh = self.add_weight((U,), "zeros", name="bh")
        # Decay parameters
        # [v2] Zero initialization inside relu made the relu input always exactly 0,
        # so the gradient was zero and these parameters never trained (γ≡1 → model = plain GRU and δ has no effect).
        # The weights are initialized with small positive values, so that for δ>0 the pre-activation is positive and the gradient is non-zero.
        dec_init = keras.initializers.RandomUniform(0.01, 0.1)
        self.w_dx = self.add_weight((F,), dec_init, name="w_dx")
        self.b_dx = self.add_weight((F,), "zeros", name="b_dx")
        self.W_dh = self.add_weight((F, U), dec_init, name="W_dh")
        self.b_dh = self.add_weight((U,), "zeros", name="b_dh")
        self.built = True

    def call(self, inputs, states, training=None):
        F = self.F
        h_prev, x_last_prev = states[0], states[1]
        x = inputs[:, :F]
        m = inputs[:, F:2 * F]
        d = inputs[:, 2 * F:3 * F]

        gamma_x = tf.exp(-tf.nn.relu(self.w_dx * d + self.b_dx))            # (b,F)
        gamma_h = tf.exp(-tf.nn.relu(tf.matmul(d, self.W_dh) + self.b_dh))  # (b,U)

        x_last = m * x + (1.0 - m) * x_last_prev
        # x_mean = 0 (the data are standardized) → decay toward zero
        x_hat = m * x + (1.0 - m) * (gamma_x * x_last)

        h_dec = gamma_h * h_prev
        x_in = tf.concat([x_hat, m], axis=-1)
        z = tf.sigmoid(tf.matmul(x_in, self.Wz) + tf.matmul(h_dec, self.Uz) + self.bz)
        r = tf.sigmoid(tf.matmul(x_in, self.Wr) + tf.matmul(h_dec, self.Ur) + self.br)
        hh = tf.tanh(tf.matmul(x_in, self.Wh) + tf.matmul(r * h_dec, self.Uh) + self.bh)
        h = (1.0 - z) * h_dec + z * hh
        return h, [h, x_last]

    def get_config(self):
        c = super().get_config()
        c.update({"units": self.units, "n_features": self.F})
        return c


# ==================================================================
# Model construction
# ==================================================================

def build_model(T: int, F: int, units: int = 32, dropout: float = 0.3) -> keras.Model:
    inp = keras.Input(shape=(T, 3 * F))
    x = layers.Masking(mask_value=0.0)(inp)        # padding steps (all zero) are ignored
    h = layers.RNN(GRUDCell(units, F))(x)
    h = layers.Dropout(dropout)(h)
    h = layers.Dense(16, activation="relu")(h)
    h = layers.Dropout(dropout)(h)
    out = layers.Dense(1, activation="sigmoid")(h)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc"),
                           keras.metrics.AUC(name="prauc", curve="PR")])
    return model


def class_weights(y: np.ndarray) -> Dict[int, float]:
    n = len(y); n1 = int(y.sum()); n0 = n - n1
    return {0: n / (2 * n0), 1: n / (2 * n1)}


def train_one(Xtr, ytr, T, F, units=32, dropout=0.3,
              max_epochs=120, seed=RANDOM_STATE, fixed_epochs=None) -> keras.Model:
    """Training with early stopping on a small inner validation set.

    [v2] fixed_epochs: if given, training runs on all data without early stopping
    (for the label-permutation test, which must train until it memorizes the random labels).
    """
    set_seeds(seed)
    model = build_model(T, F, units, dropout)
    if fixed_epochs is not None:
        model.fit(Xtr, ytr, epochs=int(fixed_epochs), batch_size=32,
                  class_weight=class_weights(ytr), verbose=0)
        return model
    from sklearn.model_selection import train_test_split
    itr, iva = train_test_split(np.arange(len(ytr)), test_size=0.15,
                                stratify=ytr, random_state=seed)
    es = keras.callbacks.EarlyStopping(monitor="val_prauc", mode="max",
                                       patience=15, restore_best_weights=True)
    model.fit(Xtr[itr], ytr[itr],
              validation_data=(Xtr[iva], ytr[iva]),
              epochs=max_epochs, batch_size=32,
              class_weight=class_weights(ytr[itr]),
              callbacks=[es], verbose=0)
    return model


# ==================================================================
# Run: CV on train + final evaluation on test
# ==================================================================

def run(csv_path: str, units: int = 32, dropout: float = 0.3, n_folds: int = 5):
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    set_seeds()

    ds = build_prognosis_dataset(csv_path)
    tr, te = patient_level_split(ds, test_size=0.3, random_state=RANDOM_STATE)
    T, F = tr.values.shape[1], tr.values.shape[2]

    mean, std = fit_obs_standardizer(tr.values, tr.mask)
    Xtr = make_grud_inputs(tr.values, tr.mask, tr.delta, mean, std)
    Xte = make_grud_inputs(te.values, te.mask, te.delta, mean, std)
    ytr, yte = tr.y, te.y

    print(f"\n  GRU-D input: {Xtr.shape}  (T={T}, F={F}, channels=3F={3*F})")

    # ── CV on train ──
    print(f"\n── Stratified {n_folds}-Fold on train (GRU-D) ──")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics = []
    for k, (tri, vai) in enumerate(skf.split(Xtr, ytr), 1):
        # [v2] Truly fold-internal preprocessing: the standardizer is fit only on the train part of this fold
        f_mean, f_std = fit_obs_standardizer(tr.values[tri], tr.mask[tri])
        Xf_tr = make_grud_inputs(tr.values[tri], tr.mask[tri], tr.delta[tri], f_mean, f_std)
        Xf_va = make_grud_inputs(tr.values[vai], tr.mask[vai], tr.delta[vai], f_mean, f_std)
        model = train_one(Xf_tr, ytr[tri], T, F, units, dropout, seed=RANDOM_STATE + k)
        prob = model.predict(Xf_va, verbose=0).ravel()
        m = binary_metrics(ytr[vai], prob)
        fold_metrics.append(m)
        print(f"    fold {k}: ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
              f"sens={m['sensitivity']:.3f}")

    import pandas as pd
    dfm = pd.DataFrame(fold_metrics)
    cv_summary = {f"{c}_mean": float(dfm[c].mean()) for c in dfm.columns}
    cv_summary.update({f"{c}_std": float(dfm[c].std()) for c in dfm.columns})
    print("  CV mean:")
    for c in ["roc_auc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity"]:
        print(f"    {c:18s}: {cv_summary[c+'_mean']:.3f} ± {cv_summary[c+'_std']:.3f}")

    # ── Final model on all of train, evaluation on test ──
    print("\n── Final evaluation on test ──")
    final = train_one(Xtr, ytr, T, F, units, dropout, seed=RANDOM_STATE)
    prob_te = final.predict(Xte, verbose=0).ravel()
    test_m = binary_metrics(yte, prob_te)
    auc_m, auc_lo, auc_hi = bootstrap_ci(yte, prob_te, "roc_auc")
    ap_m, ap_lo, ap_hi = bootstrap_ci(yte, prob_te, "pr_auc")
    print(f"    ROC-AUC : {test_m['roc_auc']:.3f}  (95% CI: {auc_lo:.3f}–{auc_hi:.3f})")
    print(f"    PR-AUC  : {test_m['pr_auc']:.3f}  (95% CI: {ap_lo:.3f}–{ap_hi:.3f})")
    for c in ["balanced_accuracy", "f1", "mcc", "sensitivity", "specificity"]:
        print(f"    {c:18s}: {test_m[c]:.3f}")

    # ── Save ──
    final.save(os.path.join(ARTIFACT_DIR, "grud_model.keras"))
    np.savez(os.path.join(ARTIFACT_DIR, "grud_test_data.npz"),
             X_test=Xte, y_test=yte, pid_test=te.pid.astype(str),
             feat_mean=mean, feat_std=std,
             feature_names=np.array(ds.feature_names))
    out = {"cv": cv_summary, "test": test_m,
           "test_ci": {"roc_auc": [auc_lo, auc_hi], "pr_auc": [ap_lo, ap_hi]},
           "units": units, "dropout": dropout, "n_folds": n_folds}
    with open(os.path.join(RESULTS_DIR, "grud_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ Saved: {ARTIFACT_DIR}/grud_model.keras , grud_test_data.npz")
    return out


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")
    run(csv)
