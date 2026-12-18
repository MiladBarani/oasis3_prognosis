# Changes in version v2

This folder is the corrected version of `../oasis3_prognosis`. All code changes are marked with the label `[v2]`
(`grep "\[v2\]" *.py`). The old version stays unchanged.

## How to run

From inside this folder (the virtual environment of the earlier folder can be used):

```powershell
..\oasis3_prognosis\oasis3\Scripts\Activate.ps1
$env:PYTHONIOENCODING = "utf-8"
.\run_all.ps1            # full pipeline with the paper label design
```

Manual order (each step needs the outputs of the earlier steps):

| # | Command | Main output |
|---|---|---|
| 1 | `python oasis_prognosis_data.py data/integrated_data.csv` | Cohort report |
| 2 | `python lgbm_baseline.py data/integrated_data.csv` | `results/lgbm_cv_results.json` |
| 3 | `python grud_model.py data/integrated_data.csv` | GRU-D model + `grud_results.json` |
| 4 | `python transformer_ablation.py data/integrated_data.csv` | Transformer model + `transformer_results.json` |
| 5 | `python xai_grud.py` | Axis 1: `xai/hypothesis.json` |
| 6 | `python sanity_grud.py data/integrated_data.csv` | Axis 2: `xai/sanity.json` |
| 7 | `python faithfulness_grud.py` | Axis 3: `xai/faithfulness.json` |
| 8 | `python triax_bootstrap.py` | `xai/triax_bootstrap.json` |
| 9 | `python treeshap_lgbm.py data/integrated_data.csv` | `xai/treeshap_lgbm.json` |
| 10 | `python confusion_consistent.py data/integrated_data.csv` | Confusion table/figure + paired comparison |
| 11 | `python multi_seed_experiment.py data/integrated_data.csv 20` | `multiseed_summary.json` (long) |
| 12 | `python triax_multiseed.py data/integrated_data.csv 20` | `xai/triax_multiseed.json` (long) |
| 13 | `python missingness_robustness.py data/integrated_data.csv 20` | `missingness_robustness.json` |
| 14 | `python make_figures.py` , `python make_figures_extended.py data/integrated_data.csv` , `python make_paradox_figure.py` | Figures |

`confusion_matrices.py` is no longer run: it trained the models again and its output did not match Table 2.
It stays only as a library of helper functions.

### Environment variables (optional)

| Variable | Default | Meaning |
|---|---|---|
| `OASIS_LABEL_MODE` | `paper` | `landmark`: real prediction horizon (see below) |
| `OASIS_POS_MIN_GAP_YEARS` | `1.0` | In landmark mode: minimum gap from the last input visit to dementia |
| `OASIS_FAITH_TARGET` | `predicted` | `positive` = behavior of the paper version (always P(class 1)) |
| `OASIS_OBSERVED_ONLY` | `1` | `0` = Spearman on all 22 features (behavior of the paper version) |

To run the sensitivity analysis with a prediction horizon:
`$env:OASIS_LABEL_MODE="landmark"; .\run_all.ps1 -Out results_landmark`

---

## List of corrections

### A) Critical bugs

1. **GRU-D: the decay parameters never trained** (`grud_model.py`).
   `w_dx`, `b_dx`, `W_dh` and `b_dh` were initialized with zero and were inside `exp(-relu(·))`. The ReLU input was always 0,
   so the gradient was also 0. In the saved model all four parameters were still exactly 0 after training: γ≡1 and Δt had no effect.
   Now they are initialized with `RandomUniform(0.01, 0.1)`. A short test showed that the biases also move away from zero.
2. **Structural zeros in Spearman** (`xai_grud.py`, `sanity_grud.py`, `faithfulness_grud.py`, `triax_*.py`, `multi_seed_experiment.py`).
   A feature that the patient never observed gets a zero attribution in all methods and all models (even random ones).
   These zeros raised the agreement (Axis 1) and the sanity similarity (Axis 2) artificially.
   Now the correlation is computed only on the observed features of each patient (`observed_features`, `spearman_row`).
   The "all features" value is also saved for comparison.
3. **Data cleaning** (`oasis_prognosis_data.py`). Before, only 999 was removed. Now values outside the valid range become NaN:
   - code 9 in binary items; 88.8/99/9999 in height; 888 in weight and blood pressure; impossible pressures.
   - FAQ>30 (131 rows) and GDS>15 (176 rows).
   - Missing/unknown APOE was −1 with mask=1 before; now it is NaN.
4. **Seed in Keras 3** (`grud_model.py`, `transformer_ablation.py`, `xai_grud.mc_dropout`).
   `np.random.seed` and `tf.random.set_seed` did not control the weight initialization and Dropout.
   Now `keras.utils.set_random_seed` is used together with `enable_op_determinism`.
   A test showed that two runs with one seed give identical weights. MC-dropout, and so ECE, are now reproducible too.

### B) Methodology

5. **Faithfulness** (`faithfulness_grud.py`, `triax_*`): the metrics now measure the change in the probability of the **predicted class**
   (the attributions are absolute values). Before, P(class 1) was always measured and patients with a negative prediction were penalized.
6. **Composite faithfulness score** follows Eq. score of the paper: S = Del + Ins + Compr − Suff, without F-corr.
   Before, F-corr was added and set to zero for occlusion.
7. **Slope in LightGBM** is now the annual rate of change: (last − first) / Δt. Before, `Age__slope` was exactly equal to the input window length,
   that is, a shortcut caused by the label design.
8. **Robustness controls** (`missingness_robustness.py`):
   - `no_leak` removes `Age__slope` and `Age__last` as well as `__seqlen`.
   - New configuration `no_missing_info`: NaNs are filled with the train median, because LightGBM also learns from the NaN pattern.
   - The CI with the Nadeau-Bengio correction is also reported.
9. **Truly fold-internal preprocessing** in the CV of the GRU-D and Transformer models.
10. **Scaler of the Transformer model** is fit only on the observed train values, as in paper section 3.3.
11. **sanity:**
    - |AUC−0.5| of the random models is reported.
    - Cascading uses real re-initialization (the layer's own initializer), not N(0, 0.1).
    - The label-permutation model is trained with a different seed and a fixed number of epochs, without early stopping, on random labels.
12. **SmoothGrad:** noise is added only to the observed cells. Before, it took the padding steps out of the masked state.
13. **multi-seed:**
    - The CI with the Nadeau-Bengio correction is also reported.
    - The significance count is directional.
    - The deterministic metrics are also saved.
    - The default is K=20 (before, it was 3).
14. **TreeSHAP:** a version without missrate and the breakdown of each column are saved. The importance unit is stated
    (sum of mean|SHAP| over the four columns, in log-odds).
15. **Transformer:** the model and the probabilities are saved in `transformer_ablation.py`. `confusion_consistent.py` loads the same model
    and no longer trains a separate one. A paired bootstrap of the AUC difference and a comparison at equal sensitivity were also added.
16. **Figures:**
    - The sanity↔faithfulness map is drawn with the exact definitions of the paper (π_san and S), with thresholds inside the axes and correct labels.
    - fig1 is drawn on the shared test set with the same kind of CI.
    - Calibration and DCA are drawn on the deterministic probabilities of Table 2.
    - The missingness plot is drawn on the real model inputs, and the swimmer plot only on the eligible cohort.
    - The robustness figure is saved at 300 dpi.
17. **Small fixes:**
    - The agreement bootstrap uses 1000 samples (as in the paper).
    - `subsample_freq=1` is set; without it, `subsample=0.8` had no effect in LightGBM.
    - The default K in `triax_multiseed` changed to 20, and the aggregation uses only the requested seeds.

### C) Optional `landmark` mode (prediction horizon)

In the paper design (default), the three-year follow-up of the negatives is inside the input window. Also, 90% of the positives have
CDR=0.5 at the last input visit. In `landmark` mode:

- **Negatives:** input = visits up to "last visit − 3 years". So there are three years of dementia-free follow-up after the window.
- **Positives:** input = visits that are at least 1 year before the first dementia.

The result is N=807 (174 positive). The suggestion is to report it at least as a sensitivity analysis.

---

## v2.1: FAQ and GDS rebuilt from the raw UDS forms

All 22 features were compared with the raw OASIS-3 forms (key: `OASISID` + `days_to_visit`). 19 features match 100%.
The changes in this version are marked with the label `[v2.1]`. Full report: `REPORT_v2.1.md` in the project root.

- **Memory_Score:** in 100% of visits it equals the MMSE of form B4 → renamed to `MMSE`.
- **FAQ_Score:** was the simple sum of the 10 B7 items, including the codes 8 and 9. Now: mean of the valid items (0..3) × 10,
  if at least 7 items are valid; otherwise NaN. (2,040 visits changed.)
- **GDS_Total:** was equal to "total GDS of form B6 + sum of the 15 items" (double counting). Now: total GDS of form B6; if NOGDS = 1 → NaN.
  (4,398 visits changed.) The removal of values above 15 in v2 in effect removed patients with high depression scores.
- **Run:** `rebuild_features.py` is step 0 in `run_all.ps1` and builds `data/integrated_data_rebuilt.csv`.
  The folder `data/raw/` must hold `functional_assessment_faq_B7.csv` and `OASIS3_UDSb6_gds.csv`.
- **clinical_metrics.py (new):** saves ECE, Brier and net benefit (DCA) for all three models in `results/clinical_metrics.json`
  and builds the combined calibration + DCA figure of the paper. Before, these numbers were not saved in any file.
- **HEIGHT=183:** one row is probably in centimeters. v2 sets it to NaN.

## v2.2: Data source: integration with a ±60-day window

- The input source is `data/integrated_data_dropin.csv` (each form is linked to the nearest CDR visit in a ±60-day window).
  All features were confirmed 100% against the raw forms; no raw record is linked to two visits, and no test from after
  the first dementia visit entered the visits before it. Missingness of the input cells fell from 33% to 21%.
- `rebuild_features.py`: the row without a CDR label is removed (one broken row); FAQ and GDS are taken from the same ±60-day record
  and are compared with the raw form before use (assert).
- `make_paradox_figure.py`: labels of points close to each other no longer overlap.
- Full report: `REPORT_v2.2.md` in the project root.
