"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
missingness_robustness.py — File 12/N
==================================================================
Robustness test against "informative missingness".

SHAP showed that the __missrate features are among the most important predictors.
This means that the model may learn the missingness pattern (which can be a site/protocol
artifact), not only the clinical values. This script trains LightGBM in
three configurations over K seeds and compares the performance:

  full         : all features (last/mean/slope/missrate + seqlen)
  no_missrate  : without missrate (control for explicit missingness)
  values_only  : only last and mean (raw clinical values; no slope/missrate/seqlen)

Interpretation:
  If no_missrate ≈ full → the signal is mainly clinical (no concern).
  If no_missrate ≪ full → the model relies on the missingness pattern (must be discussed).

Run:
    python missingness_robustness.py data\\integrated_data.csv 10

Output: results/missingness_robustness.json , results/figures/ext_s7_missingness_robustness.png
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.stdout.reconfigure(encoding="utf-8")
from oasis_prognosis_data import build_prognosis_dataset, patient_level_split
from lgbm_baseline import build_tabular_features, make_lgbm, binary_metrics

RESULTS = "results"
FIG = os.path.join(RESULTS, "figures")
BASE_SEED = 42

CONFIGS = {
    "full":        lambda c: True,
    "no_missrate": lambda c: not c.endswith("__missrate"),
    # Design-leakage control: seqlen is correlated with the label (positives have only the visits
    # before dementia). This config removes both missrate and seqlen
    # to see whether the model relies on the sequence-length artifact.
    # [v2] Besides seqlen, the columns that encode the input window length are also
    # removed: Age__slope (in the earlier version exactly = window length) and Age__last (= start age + window length).
    "no_leak":     lambda c: ((not c.endswith("__missrate")) and c != "__seqlen"
                              and c not in WINDOW_LENGTH_COLS),
    "values_only": lambda c: ((c.endswith("__last") or c.endswith("__mean"))
                              and c not in WINDOW_LENGTH_COLS),
    # [v2] Full removal of missingness information: the same as values_only, but NaNs are filled with the train median,
    # because LightGBM also learns from the NaN pattern itself ("never observed").
    "no_missing_info": lambda c: ((c.endswith("__last") or c.endswith("__mean"))
                                  and c not in WINDOW_LENGTH_COLS),
}
WINDOW_LENGTH_COLS = {"Age__slope", "Age__last"}
IMPUTE_CONFIGS = {"no_missing_info"}


def select(cols, keep):
    return [c for c in cols if keep(c)]


def run(csv_path: str, K: int = 10):
    os.makedirs(FIG, exist_ok=True)
    ds = build_prognosis_dataset(csv_path, verbose=False)
    print(f"  Dataset: N={len(ds)} | {K} seeds | three configurations\n")

    per = {name: {"roc": [], "pr": []} for name in CONFIGS}
    ncols = {}
    for s in range(K):
        seed = BASE_SEED + s
        tr, te = patient_level_split(ds, test_size=0.3, random_state=seed)
        Xtr, cols = build_tabular_features(tr)
        Xte, _ = build_tabular_features(te)
        Xtr = pd.DataFrame(Xtr, columns=cols)
        Xte = pd.DataFrame(Xte, columns=cols)
        spw = float((tr.y == 0).sum() / max((tr.y == 1).sum(), 1))

        line = f"  seed {s+1}/{K}: "
        for name, keep in CONFIGS.items():
            use = select(cols, keep)
            ncols[name] = len(use)
            A_tr, A_te = Xtr[use], Xte[use]
            if name in IMPUTE_CONFIGS:
                med = A_tr.median()                      # from train only
                A_tr = A_tr.fillna(med); A_te = A_te.fillna(med)
            clf = make_lgbm(spw)
            clf.fit(A_tr, tr.y)
            m = binary_metrics(te.y, clf.predict_proba(A_te)[:, 1])
            per[name]["roc"].append(m["roc_auc"])
            per[name]["pr"].append(m["pr_auc"])
            line += f"{name}={m['roc_auc']:.3f}  "
        print(line)

    def agg(vals):
        v = np.array(vals); mean = v.mean()
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        half = student_t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v)) if len(v) > 1 else 0.0
        # [v2] Nadeau-Bengio correction for overlapping repeated splits (test/train = 0.3/0.7)
        half_nb = (student_t.ppf(0.975, len(v) - 1) * sd * np.sqrt(1 / len(v) + 0.3 / 0.7)
                   if len(v) > 1 else 0.0)
        return {"mean": float(mean), "std": float(sd),
                "ci95": [float(mean - half), float(mean + half)],
                "ci95_nadeau_bengio": [float(mean - half_nb), float(mean + half_nb)],
                "values": [float(x) for x in v]}

    summary = {name: {"n_features": ncols[name],
                      "roc_auc": agg(per[name]["roc"]),
                      "pr_auc": agg(per[name]["pr"])}
               for name in CONFIGS}

    print("\n  " + "=" * 56)
    print(f"  {'Configuration':14s} {'#Features':>7s} {'ROC-AUC (95% CI)':>26s}")
    for name in CONFIGS:
        r = summary[name]["roc_auc"]
        print(f"  {name:14s} {summary[name]['n_features']:>7d}   "
              f"{r['mean']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")

    drop = summary["full"]["roc_auc"]["mean"] - summary["no_missrate"]["roc_auc"]["mean"]
    print(f"\n  AUC drop when missrate is removed: {drop:+.3f}")
    if drop < 0.01:
        print("  → Removing missrate has almost no effect: the signal is mainly clinical. ✅")
    elif drop < 0.03:
        print("  → Small drop: missingness has a secondary role.")
    else:
        print("  → Clear drop: the model relies on the missingness pattern (discuss in Limitations).")

    # Drop caused by removing seqlen (design-leakage control)
    drop_leak = (summary["no_missrate"]["roc_auc"]["mean"]
                 - summary["no_leak"]["roc_auc"]["mean"])
    print(f"  Additional AUC drop when seqlen and the window-length columns are removed (on no_missrate): {drop_leak:+.3f}")
    if drop_leak < 0.01:
        print("  → seqlen alone is not a shortcut: no concern. ✅")
    elif drop_leak < 0.03:
        print("  → seqlen has a small role: mention it in Limitations.")
    else:
        print("  → seqlen is a clear shortcut: the model partly uses the design artifact "
              "(must be discussed explicitly in Limitations).")

    # [v2] Drop with full removal of missingness information (missrate + seqlen + NaN pattern)
    drop_mi = summary["full"]["roc_auc"]["mean"] - summary["no_missing_info"]["roc_auc"]["mean"]
    print(f"  AUC drop with full removal of missingness information (no NaN, no missrate/seqlen): {drop_mi:+.3f}")

    with open(os.path.join(RESULTS, "missingness_robustness.json"), "w",
              encoding="utf-8") as f:
        json.dump({"K": K, "summary": summary,
                   "roc_drop_full_minus_nomissrate": float(drop),
                   "roc_drop_nomissrate_minus_noleak": float(drop_leak),
                   "roc_drop_full_minus_no_missing_info": float(drop_mi),
                   "window_length_cols_removed_in_no_leak": sorted(WINDOW_LENGTH_COLS)}, f,
                  indent=2, ensure_ascii=False)

    # ── Figure ──
    names = list(CONFIGS.keys())
    nconf = len(names)
    means = [summary[n]["roc_auc"]["mean"] for n in names]
    errs = [[means[i] - summary[n]["roc_auc"]["ci95"][0] for i, n in enumerate(names)],
            [summary[n]["roc_auc"]["ci95"][1] - means[i] for i, n in enumerate(names)]]
    labels = [f"{n}\n({summary[n]['n_features']} feat.)" for n in names]
    palette = ["#2c6fbb", "#7a8450", "#e0913a", "#d1495b", "#6a4ca0", "#3a3a3a"]
    colors = [palette[i % len(palette)] for i in range(nconf)]
    fig, ax = plt.subplots(figsize=(max(6.4, 1.7 * nconf), 4.6))
    bars = ax.bar(range(nconf), means, yerr=errs, capsize=5,
                  color=colors, edgecolor="white")
    for i, (m, n) in enumerate(zip(means, names)):
        hi_err = summary[n]["roc_auc"]["ci95"][1] - m
        ax.text(i, m + hi_err + 0.006, f"{m:.3f}", ha="center", fontsize=10)
    ax.set_xticks(range(nconf)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("ROC-AUC (mean ± 95% CI)")
    ax.set_ylim(min(means) - 0.05, max(means) + 0.06)
    ax.set_title(f"Missingness robustness — LightGBM ({K} seeds)")
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(f"{FIG}/ext_s7_missingness_robustness.png", dpi=300)  # [v2] 300 dpi; plt.close(fig)
    print(f"\n  ✅ Saved: {RESULTS}/missingness_robustness.json , "
          f"{FIG}/ext_s7_missingness_robustness.png")
    return summary


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 20   # [v2] default 20, as in the paper
    run(csv, K)