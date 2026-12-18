# TriAx: A Three-Axis Explanation Audit Showing that Agreement Does Not Certify Trust in Dementia Prognosis

This repository contains the code of the TriAx paper (manuscript under submission, version 2.9; data, models and locked results of release v2.2). It is archived on Zenodo as version v2.9-peerj: [https://doi.org/10.5281/zenodo.23975368](https://doi.org/10.5281/zenodo.23975368) (concept DOI; it resolves to the latest version). It builds a leakage-controlled task of progression to dementia from the OASIS-3 cohort and trains three models on it: LightGBM, GRU-D and a small Transformer. It then audits the explanations of the GRU-D model with five attribution methods on three axes: cross-method agreement, sanity (dependence on the learned weights) and faithfulness (impact on the prediction). The audit tests whether the two validity axes rank the methods in the same order, and checks how robust the answer is.

Version v2.9 (tag `v2.9-peerj`): all comments, docstrings and printed messages are now in English. No code logic changed: for every `.py` file, the syntax tree is identical to v2.6-hiss when all string constants are masked, so all results stay the same.

---

## Key findings

All numbers below are read from the locked JSON files in `results/` (primary design) and `results_landmark/` (landmark design). The note in brackets after each number points to its source in the table at the end of this section.

1. **Test bed.** The eligible cohort has N = 994 participants who are non-demented at baseline, split at the patient level into 695 training and 299 test participants [1]. On the shared test set, LightGBM reaches ROC-AUC 0.943 (95% CI 0.911 to 0.969) and GRU-D 0.922 (0.886 to 0.951), and the Transformer 0.892 [2]. LightGBM is slightly better than GRU-D (paired ΔROC-AUC = 0.022, 95% CI 0.001 to 0.044, p = 0.044), and both are better than the Transformer (p = 0.005 and p = 0.049) [3]. Over 20 re-drawn splits, GRU-D reaches 0.927 ± 0.018 (Nadeau–Bengio corrected 95% interval 0.901 to 0.953) [4]. The audited model is therefore competitive.
2. **Sanity is reported as a continuous similarity.** For each method, sanity is the Spearman similarity between the attributions of the trained model and of a weight-randomized model (mean over 5 re-initializations; lower means more model-dependent). It is −0.001 for saliency and SmoothGrad, 0.444 for Gradient × Input, 0.409 for Integrated Gradients and 0.343 for occlusion [5]. The randomized models score near chance on the true labels (mean ROC-AUC 0.458) [5]. A low similarity is treated as a necessary condition, not as evidence of trust.
3. **Sanity and faithfulness rank the methods in opposite directions.** The faithfulness score S = Del-AOPC + Ins-AOPC + Comprehensiveness − Sufficiency is highest for occlusion (0.491) and Integrated Gradients (0.480) and lowest for saliency (0.272) and SmoothGrad (0.282) [6]. The Spearman correlation between the two rankings is ρ = −0.60 on the representative model [7]. Binder et al. (CVPR 2023) reported a gap of this kind between randomization-based sanity checks and faithfulness for image classifiers; this repository confirms it in a clinical, mask-gated longitudinal model.
4. **The inversion is robust.** ρ is negative in all 1,000 bootstrap resamples of the test patients (95% interval −0.70 to −0.50) [7] and in all 20 retrained models (mean −0.58, range −0.70 to −0.50) [8]. Under the landmark design (N = 807, 174 progressors, at least one year between the input window and diagnosis), ρ = −0.60 on the representative model, negative in 999 of 1,000 resamples and in all 20 retrained models [9]. Discrimination barely changes in that design (LightGBM 0.952, GRU-D 0.939, paired p = 0.32) [10]. With eight definitions of the faithfulness score, ρ is negative in 20 of 20 models under every definition in the primary design. In the landmark design, sufficiency alone is the weakest signal (−Sufficiency: ρ < 0 in 15 of 20 models), while S keeps ρ < 0 in all 20 [11].
5. **Structural zeros inflate rank-based metrics.** In a mask-gated model, a feature never measured for a patient gets an attribution of exactly zero from every method and under any weights. On average, 2.6 of the 22 features are never observed per test patient [12]. Counting these shared zeros raises mean cross-method agreement from 0.684 to 0.761, and raises the sanity similarity of saliency from −0.001 to 0.277 [12]. In a toy example, two methods that rank four observed features in unrelated orders have ρ = 0.00; adding two or three never-observed features scored zero by both raises ρ to 0.71 or 0.81 [13]. All rank-based metrics in the audit are therefore computed over each patient's observed features only.

**Sources of the numbers above**

| Note | Numbers | File and key |
|---|---|---|
| [1] | 994; 695 / 299 | `results/xai/variable_summary.json` → `cohort_n`; `results/lgbm_cv_results.json` → `n_train`, `n_test` |
| [2] | 0.943 (0.911–0.969); 0.922 (0.886–0.951); 0.892 | `results/lgbm_cv_results.json`, `results/grud_results.json`, `results/transformer_results.json` → `test.roc_auc`, `test_ci.roc_auc` |
| [3] | 0.022 (0.001–0.044), p = 0.044; p = 0.005; p = 0.049 | `results/confusion_consistent.json` → `paired_comparison` |
| [4] | 0.927 ± 0.018; 0.901–0.953 | `results/multiseed_summary.json` → `aggregate.roc_auc_deterministic` (`mean`, `std`, `ci95_nadeau_bengio`) |
| [5] | −0.001, −0.001, 0.444, 0.409, 0.343; 0.458 | `results/xai/sanity.json` → `full_randomization_similarity`, `auc_randomized` |
| [6] | 0.491, 0.480, 0.272, 0.282 | `results/xai/faithfulness.json` → `composite_S` |
| [7] | −0.60; 1,000 resamples; −0.70 to −0.50 | `results/xai/triax_bootstrap.json` → `point.rho`, `B`, `bootstrap.p_rho_negative`, `bootstrap.rho_ci95` |
| [8] | 20 of 20; −0.58; −0.70 to −0.50 | `results/xai/triax_multiseed.json` → `aggregate` |
| [9] | 807 (564 + 243), 174 progressors; −0.60; 999 / 1,000; 20 of 20 | `results_landmark/lgbm_cv_results.json` → `n_train`, `n_test`, `positive_rate`; `results_landmark/xai/triax_bootstrap.json`; `results_landmark/xai/triax_multiseed.json` |
| [10] | 0.952; 0.939; p = 0.32 | `results_landmark/lgbm_cv_results.json`, `results_landmark/grud_results.json` → `test.roc_auc`; `results_landmark/confusion_consistent.json` → `paired_comparison.LightGBM_minus_GRU-D.p_two_sided` (0.317) |
| [11] | 20 of 20 per definition; 15 of 20 | `results/xai/composite_sensitivity.json`, `results_landmark/xai/composite_sensitivity.json` → `summary.*.n_rho_negative` |
| [12] | 2.6 (2.58); 0.684 → 0.761; −0.001 → 0.277 | `results/xai/structural_zero_effect.json` → `mean_never_observed_features_per_patient`, `agreement`, `sanity_weight_randomization.saliency` |
| [13] | 0.00, 0.71, 0.81 | `results/xai/structural_zero_example.json` → `rho_by_number_of_shared_zeros` (`0`, `2`, `3`) |

---

## Repository structure

All scripts run from the project root and write under `results/` (git-ignored). "Pipeline" scripts build data, train models or compute attributions. "Standalone" scripts were added in v2.3 and v2.4; they do not train anything and only read saved files (JSON, CSV or saved models).

| Script | Type | Purpose | Main inputs | Outputs |
|---|---|---|---|---|
| `rebuild_features.py` | Pipeline | Drops visits without a CDR label, rebuilds FAQ (prorated) and checks GDS against the raw UDS forms, renames `Memory_Score` to `MMSE` | `data/integrated_data_dropin.csv`, `data/raw/` | `data/integrated_data_rebuilt.csv`, `data/integrated_data_rebuilt_report.json` |
| `oasis_prognosis_data.py` | Pipeline (module) | Data module imported by all other scripts: longitudinal tensor (values, mask, time gaps), progression label, patient-level split, train-only imputer and scaler. Run alone, it prints the cohort summary | rebuilt CSV | console only |
| `lgbm_baseline.py` | Pipeline | LightGBM on per-patient aggregates (last, mean, annualized change, missing rate, sequence length); repeated CV and test set | rebuilt CSV | `results/lgbm_cv_results.json`, `lgbm_feature_importance.csv`, `lgbm_model.txt` |
| `grud_model.py` | Pipeline | GRU-D model (Che et al., 2018); CV and test evaluation; saves the representative model (seed 42) | rebuilt CSV | `results/grud_results.json`, `artifacts/grud_model.keras`, `artifacts/grud_test_data.npz` |
| `transformer_ablation.py` | Pipeline | Small Transformer on imputed inputs (capacity check) | rebuilt CSV | `results/transformer_results.json`, `artifacts/transformer_model.keras`, `artifacts/transformer_test_probs.npz` |
| `xai_grud.py` | Pipeline | Five attribution methods on GRU-D; cross-method agreement; MC-dropout uncertainty; agreement vs uncertainty and correctness | saved GRU-D model | `results/xai/agreement_matrix.csv`, `per_patient_xai.json`, `hypothesis.json` |
| `sanity_grud.py` | Pipeline | Weight randomization (5 re-initializations), cascading randomization and label permutation | saved GRU-D model, rebuilt CSV | `results/xai/sanity.json` |
| `faithfulness_grud.py` | Pipeline | Deletion and insertion AOPC, comprehensiveness, sufficiency, faithfulness correlation (occlusion excluded) | saved GRU-D model | `results/xai/faithfulness.json` |
| `triax_bootstrap.py` | Pipeline | Bootstrap of ρ(π_san, π_faith) over test patients (B = 1,000) on the representative model | saved GRU-D model | `results/xai/triax_bootstrap.json` |
| `treeshap_lgbm.py` | Pipeline | TreeSHAP on LightGBM and its agreement with the GRU-D attributions | rebuilt CSV, `per_patient_xai.json` | `results/xai/treeshap_lgbm.json`, `treeshap_feature_importance.csv` |
| `confusion_consistent.py` | Pipeline | Confusion matrices and paired bootstrap comparison of the three models on the saved models | saved models, rebuilt CSV | `results/confusion_consistent.json`, `artifacts/test_probs.npz`, `figures/fig10_confusion_matrices_consistent.png` |
| `multi_seed_experiment.py` | Pipeline (trains K models) | Full GRU-D experiment over K re-drawn splits (seeds 42 to 61) | rebuilt CSV, K | `results/multiseed_summary.json` |
| `triax_multiseed.py` | Pipeline (trains K models) | Sanity and faithfulness on each of the K models; ρ and family-level reversal per seed | rebuilt CSV, K | `results/xai/triax_multiseed.json` |
| `missingness_robustness.py` | Pipeline (trains LightGBM K times) | Nested feature sets: how much of the signal comes from missingness and window length | rebuilt CSV, K | `results/missingness_robustness.json`, `figures/ext_s7_missingness_robustness.png` |
| `make_figures.py` | Pipeline (figures) | Figures fig1 to fig8 (model comparison, ROC/PR, agreement, sanity, faithfulness, hypothesis, TreeSHAP, calibration) | JSON files, saved GRU-D model | `results/figures/fig1_*.png` to `fig8_*.png` |
| `make_figures_extended.py` | Pipeline (figures) | CONSORT flow, missingness, swimmer plot, decision curve, SHAP beeswarm, temporal profile | rebuilt CSV, saved models | `results/figures/ext_s1_consort.png` to `ext_s6_temporal.png` |
| `make_paradox_figure.py` | Pipeline (figures) | Original sanity–faithfulness map (with the verdict bands of v2.2; replaced in the paper by the v2.3 version) | `sanity.json`, `faithfulness.json` | `results/figures/fig9_sanity_faithfulness_map.png` |
| `clinical_metrics.py` | Pipeline (figures) | Calibration (ECE, Brier) and decision-curve numbers; combined calibration and DCA figure | `artifacts/test_probs.npz`, `fig8_calibration.png`, `ext_s4_dca.png` | `results/clinical_metrics.json`, `figures/Fig_3_calibration_dca.png` |
| `confusion_matrices.py` | Helper only | Kept as a library of helper functions; it retrains the models, so its output does not match the saved models. Not used for the paper | | |
| `composite_sensitivity.py` | Standalone (v2.3) | ρ and family-level reversal under eight definitions of the faithfulness score, per seed | `results*/xai/triax_multiseed.json` | `results*/xai/composite_sensitivity.json` |
| `structural_zero_effect.py` | Standalone (v2.3; loads saved models, no training) | Agreement and sanity similarity over observed features vs all 22 features | saved GRU-D model, `sanity.json`, `hypothesis.json` | `results*/xai/structural_zero_effect.json` |
| `structural_zero_example.py` | Standalone (v2.3) | Toy example of the structural-zero artefact | none | `results/xai/structural_zero_example.json` |
| `make_paradox_figure_v23.py` | Standalone (v2.3) | Sanity–faithfulness map without verdict bands | `sanity.json`, `faithfulness.json` | `results/figures/fig9_sanity_faithfulness_map_v2.3.png` |
| `variable_summary_v24.py` | Standalone (v2.4; reads the CSV only) | Table of the 22 input variables (description, form, valid range, unit, missingness) | rebuilt CSV | `results/xai/variable_summary.json` |
| `make_figures_v24.py` | Standalone (v2.4) | Figures V1 to V4 of v2.4 and the missingness figure with descriptive labels | JSON files of both designs | `results/figures/figV1_audit_v2.4`, `figV2_robustness_v2.4`, `figV3_structural_zeros_v2.4`, `figS_landmark_timeline_v2.4`, `figS_missingness_v2.4` (`.png`, `.pdf`) |
| `make_figure_main_v24.py` | Standalone (v2.4b) | Combined audit figure (first layout) and the agreement matrix on its own | JSON files of both designs | `results/figures/figMain_audit_v2.4`, `figS_agreement_matrix_v2.4` (`.png`, `.pdf`) |
| `make_figures_v24c.py` | Standalone (v2.4c) | Final combined audit figure (Fig. 4) and landmark timeline (Fig. 2), both at text width with fonts of at least 8 pt | JSON files of both designs | `results/figures/figMain_audit_v2.4c`, `fig_landmark_timeline_v2.4c` (`.png`, `.pdf`) |
| `make_figures_v25.py` | Standalone (v2.5) | Figs. 2 and 4 of the HISS version (same layout as v2.4c, fonts at least 8 pt at the 6.30 in text width) and a two-column CONSORT draft | JSON files of both designs; rebuilt CSV (cohort counts) | `results/figures/figMain_audit_v2.5`, `fig_landmark_timeline_v2.5`, `fig_consort_v2.5` (`.png`, `.pdf`) |
| `make_figures_v25b.py` | Standalone (v2.5b) | Fig. 3 (CONSORT) for one column: 84 mm wide, 9 pt fonts, same counts | rebuilt CSV (cohort counts) | `results/figures/fig_consort_v2.5b` (`.png`, `.pdf`) |
| `make_figures_v26.py` | Standalone (v2.6) | Figs. 4 (ROC and reliability curves, 6.30 in) and 5 (agreement matrix, 3.00 in) of the main text, Figs. S3 (precision-recall) and S4 (decision curve) of the Supplement (4.0 in); fixed canvas, every text at least 8 pt; stops unless ROC-AUC 0.922, PR-AUC 0.667, ECE 0.110 and offset +0.045 are reproduced | `results/artifacts/test_probs.npz`, `results/xai/agreement_matrix.csv`, `results/clinical_metrics.json` | `results/figures/figMain_roc_calibration_v2.6`, `figMain_agreement_v2.6`, `figS_pr_v2.6`, `figS_dca_v2.6` (`.png`, `.pdf`) |

Other files: `run_all.ps1` runs the pipeline scripts of release v2.2 in order (not the standalone scripts); `requirements.txt` and `requirements_lock.txt` list the dependencies; `CHANGES_v2.md` lists the corrections made in v2.0; `VERSION` holds the code release (2.2).

The figure scripts of v2.4 to v2.6 never overwrite an existing output; delete the old file first if you want to redraw it.

---

## Data

The raw data are third-party data. They belong to the Open Access Series of Imaging Studies (OASIS), and this study used the OASIS-3 release (LaMontagne et al., 2019, [doi:10.1101/2019.12.13.19014902](https://doi.org/10.1101/2019.12.13.19014902)). The OASIS-3 data are available to any researcher from OASIS ([oasis-brains.org](https://www.oasis-brains.org/)) after registration and acceptance of the OASIS data use terms. We share no participant-level data; the released code rebuilds the analysis dataset from the OASIS-3 files. We accessed the data through the same procedure.

Place these files before running:

| File | Content |
|---|---|
| `data/integrated_data_dropin.csv` | One row per CDR visit. The other assessment forms are attached to the nearest CDR visit within ±60 days. Columns include `OASISID`, `days_to_visit`, the clinical measures, and `CDRTOT` / `Label` |
| `data/raw/functional_assessment_faq_B7.csv` | Raw UDS form B7 (FAQ), used to rebuild the FAQ total |
| `data/raw/OASIS3_UDSb6_gds.csv` | Raw UDS form B6 (GDS), used to check the GDS total |

`rebuild_features.py` writes the model input `data/integrated_data_rebuilt.csv`. The `data/` folder and all `*.csv` files are git-ignored.

The task includes only participants who are non-demented at their first visit (CDR 0 or 0.5). The label is progression to dementia (CDR ≥ 1) at a later visit; stable participants need at least three years of follow-up. The variables that define the label (CDR) are excluded from the inputs.

---

## Installation

The results were produced with Python 3.13.5 on Windows.

```bash
git clone https://github.com/MiladBarani/oasis3_prognosis.git
cd oasis3_prognosis
python -m venv oasis3
# Windows: .\oasis3\Scripts\Activate.ps1      macOS/Linux: source oasis3/bin/activate
pip install -r requirements_lock.txt   # exact versions used for the paper
# or: pip install -r requirements.txt  # unpinned
```

**Windows note.** Some files inside the TensorFlow package have very long paths. If Windows long path support is off and the virtual environment sits in a deep folder, `pip install` stops with "No such file or directory" under `site-packages\tensorflow\include`. Enable long paths (see the pip documentation) or create the environment in a short folder.

Main pinned versions in `requirements_lock.txt`: numpy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, scipy 1.17.1, tensorflow 2.21.0, keras 3.14.1, lightgbm 4.6.0, shap 0.52.0, matplotlib 3.11.0, pillow 12.2.0.

`requirements.txt` lists exactly the third-party packages that the scripts import: numpy, pandas, scikit-learn, scipy, matplotlib, tensorflow, lightgbm, shap and pillow. `keras` is imported directly and is installed with `tensorflow`. In v2.4e, `statsmodels`, `Boruta` and `imbalanced-learn` were removed from both files because no script imports them and no other package needs them; `pillow` was added because `clinical_metrics.py` imports it. `requirements_lock.txt` is a UTF-8 text file.

---

## Reproducing the results

### Hardware and runtime

The locked results were produced on a CPU only (native Windows; TensorFlow does not use a GPU there). From the time stamps in the run logs, the full pipeline took about 1 h 25 min for the primary design and about 1 h 20 min for the landmark design. Most of this time goes to the K = 20 retrained models (about 3 min per model in `triax_multiseed.py`). `structural_zero_effect.py` takes about 5 min for both designs, and each figure script takes under 1 min.

### Step 1. Pipeline, primary design

```powershell
$env:PYTHONIOENCODING = "utf-8"
python rebuild_features.py       data/integrated_data_dropin.csv data/raw data/integrated_data_rebuilt.csv
python oasis_prognosis_data.py   data/integrated_data_rebuilt.csv
python lgbm_baseline.py          data/integrated_data_rebuilt.csv
python grud_model.py             data/integrated_data_rebuilt.csv
python transformer_ablation.py   data/integrated_data_rebuilt.csv
python xai_grud.py
python sanity_grud.py            data/integrated_data_rebuilt.csv
python faithfulness_grud.py
python triax_bootstrap.py
python treeshap_lgbm.py          data/integrated_data_rebuilt.csv
python confusion_consistent.py   data/integrated_data_rebuilt.csv
python multi_seed_experiment.py  data/integrated_data_rebuilt.csv 20
python triax_multiseed.py        data/integrated_data_rebuilt.csv 20
python missingness_robustness.py data/integrated_data_rebuilt.csv 20
python make_figures.py
python make_figures_extended.py  data/integrated_data_rebuilt.csv
python make_paradox_figure.py
python clinical_metrics.py
```

The same steps run with `./run_all.ps1`.

### Step 2. Pipeline, landmark design

`run_all.ps1` always writes to `results/` and renames it at the end, so move the primary results aside first:

```powershell
Rename-Item results results_primary
$env:OASIS_LABEL_MODE = "landmark"; ./run_all.ps1 -Out results_landmark
Remove-Item Env:OASIS_LABEL_MODE
Rename-Item results_primary results
```

### Step 3. Standalone scripts of v2.3 to v2.6 (no training)

They need both `results/` and `results_landmark/`. Run them in this order:

```powershell
python structural_zero_example.py
python composite_sensitivity.py   results results_landmark
python structural_zero_effect.py  results results_landmark
python variable_summary_v24.py
python make_paradox_figure_v23.py results
python make_figures_v24.py
python make_figure_main_v24.py
python make_figures_v24c.py
python make_figures_v25.py
python make_figures_v25b.py
python make_figures_v26.py
```

`make_figures_v24.py`, `make_figure_main_v24.py` and `make_figures_v24c.py` also read `results_v2.1_backup/xai/triax_bootstrap.json` and `triax_multiseed.json` (the "same-day" rows of Fig. 4). These two files come from the run of release v2.1 (tag `v2.1`), which used the same-day integration of the forms (`data/integrated_data.csv`). They are not produced by the v2.2 pipeline.

**Check of these commands (29 Oct 2026).** All commands of Step 3 and the four figure scripts of Step 1 were run again on a copy of the repository. The six JSON files written in Step 3 are identical to the locked files, and every figure used in the paper is byte-identical. The training commands of Steps 1 and 2 were not re-run; their scripts and arguments were checked.

### Paper item → script → output

| Paper item | Script | Output file |
|---|---|---|
| Fig. 1 Pipeline overview | drawn by hand (`Graphics/Graphics.vsdx`, outside this repository) | |
| Fig. 2 Landmark design timeline | `make_figures_v25.py` | `results/figures/fig_landmark_timeline_v2.5.pdf` |
| Fig. 3 Cohort selection (CONSORT, one column) | drawn by hand in Visio (since paper v2.5i; outside this repository). The counts match the output of `make_figures_v25b.py` | `fig3_consort_visio.png` in the paper folder |
| Fig. 4 ROC and reliability curves | `make_figures_v26.py` | `results/figures/figMain_roc_calibration_v2.6.pdf` |
| Fig. 5 Agreement matrix (one column) | `make_figures_v26.py` | `results/figures/figMain_agreement_v2.6.pdf` |
| Fig. 6 Combined audit figure | `make_figures_v25.py` | `results/figures/figMain_audit_v2.5.pdf` |
| Table 1 Positioning among XAI-evaluation works | literature (no script) | |
| Table 2 The 22 input variables (form, missingness) | `variable_summary_v24.py` | `results/xai/variable_summary.json` |
| Table 3 Discrimination | `lgbm_baseline.py`, `grud_model.py`, `transformer_ablation.py`, `multi_seed_experiment.py` | `lgbm_cv_results.json`, `grud_results.json`, `transformer_results.json`, `multiseed_summary.json` |
| Table 4 Sanity and faithfulness per method | `sanity_grud.py`, `faithfulness_grud.py` | `results/xai/sanity.json`, `faithfulness.json` |
| Algorithm 1 TriAx | written by hand | |
| Table S1 Prior prediction studies | literature (no script) | |
| Table S2 Model settings | constants in the code | |
| Table S3 Structural zeros, both designs | `structural_zero_effect.py` | `results*/xai/structural_zero_effect.json` |
| Table S4 Rank counts over 20 models | `triax_multiseed.py` | `results/xai/triax_multiseed.json` |
| Table S5 Faithfulness definitions | `composite_sensitivity.py` | `results*/xai/composite_sensitivity.json` |
| Table S6 Primary vs landmark design | pipeline of both designs | JSON files of `results/` and `results_landmark/` |
| Table S7 Agreement vs uncertainty and correctness | `xai_grud.py`, `multi_seed_experiment.py` | `results/xai/hypothesis.json`, `multiseed_summary.json` |
| Fig. S1 Missingness per variable | `make_figures_v24.py` | `results/figures/figS_missingness_v2.4.png` |
| Fig. S2 LightGBM missingness robustness | `missingness_robustness.py` | `results/figures/ext_s7_missingness_robustness.png` |
| Fig. S3 Precision-recall curve | `make_figures_v26.py` | `results/figures/figS_pr_v2.6.pdf` |
| Fig. S4 Decision curve | `make_figures_v26.py` | `results/figures/figS_dca_v2.6.pdf` |
| Fig. S5 Confusion matrices | `confusion_consistent.py` | `results/figures/fig10_confusion_matrices_consistent.png` |
| Fig. S6 Sanity vs faithfulness map | `make_paradox_figure_v23.py` | `results/figures/fig9_sanity_faithfulness_map_v2.3.png` |
| Table S8 Valid ranges and units of the 22 variables | `variable_summary_v24.py` | `results/xai/variable_summary.json` |
| Algorithm S1 Cohort and per-seed protocol | written by hand | |

This table is for paper v2.6 (HISS). **Fig. 1 and Fig. 3 are Visio diagrams; all other figures come from scripts.** The fonts of Fig. 1 are fixed by hand, and the counts in Fig. 3 match the cohort counts of `make_figures_v25b.py`. **Check (12 Nov 2026):** every other image used by the paper and the Supplement was compared with the output file above by SHA-256, and all are identical (including `fig10_confusion_matrices_consistent.png`, which the paper folder stores as `fig10_confusion_matrices.png`). `make_figures_v26.py` writes byte-identical PNG and PDF files on every run.

---

## Results layout

`results/` (primary design) and `results_landmark/` (landmark design) have the same layout. Each has a `VERSION.txt`.

| File | Content |
|---|---|
| `lgbm_cv_results.json` | LightGBM CV and test metrics, test CIs, cohort sizes and positive rate |
| `grud_results.json` | GRU-D CV and test metrics and test CIs |
| `transformer_results.json` | Transformer CV and test metrics and test CIs |
| `multiseed_summary.json` | GRU-D over K = 20 splits: per-seed metrics, means, SDs, 95% and Nadeau–Bengio intervals |
| `confusion_consistent.json` | Confusion matrices at threshold 0.5, paired bootstrap comparisons, matched-sensitivity operating points |
| `clinical_metrics.json` | Calibration (ECE, Brier, mean prediction) and decision-curve net benefit |
| `missingness_robustness.json` | LightGBM ROC-AUC for nested feature sets over K seeds |
| `xai/sanity.json` | Sanity similarities (weight randomization, label permutation, cascading) and the AUC of the randomized models |
| `xai/faithfulness.json` | Del-AOPC, Ins-AOPC, comprehensiveness, sufficiency, faithfulness correlation and S per method |
| `xai/hypothesis.json` | Mean agreement (observed and all features) and its relation to uncertainty and correctness |
| `xai/per_patient_xai.json` | Per-patient attributions, predictions, uncertainty and agreement |
| `xai/agreement_matrix.csv` | Mean pairwise agreement between the five methods |
| `xai/treeshap_lgbm.json` | TreeSHAP importances and their agreement with the GRU-D attributions |
| `xai/triax_bootstrap.json` | ρ(π_san, π_faith) and family-level reversal on the representative model, with B = 1,000 bootstrap resamples |
| `xai/triax_multiseed.json` | ρ and family-level reversal for each of the 20 retrained models |
| `xai/composite_sensitivity.json` | ρ under eight definitions of the faithfulness score, per seed and summarized |
| `xai/structural_zero_effect.json` | Agreement and sanity similarity over observed vs all features |
| `xai/structural_zero_example.json` | The toy example (ρ by number of shared zeros) |
| `xai/variable_summary.json` | The 22 variables with form, range, unit and missingness |
| `artifacts/` | Saved models and test tensors used by the explanation scripts |
| `figures/` | All figures (PNG at 300 dpi; v2.4 figures also as PDF) |

---

## Reproducibility notes

- **Leakage control.** Splitting is at the patient level (70/30). Imputation, scaling and all feature statistics are fit on the training data only. The label-defining CDR variables are excluded from the inputs.
- **Seeds.** All random sources are set with `keras.utils.set_random_seed`, and op determinism is enabled. The representative model uses seed 42; the K = 20 retrained models use seeds 42 to 61, so the seed-42 retrain reproduces the representative model exactly. The weight-randomization sanity test uses the seeds 123, 321, 777, 999 and 2024, and the bootstrap uses seed 42. Other hardware or library versions may change the last decimals.
- **Variance over splits.** The 20 retrained models share one cohort, so their estimates are not independent. The Nadeau–Bengio corrected interval is reported for repeated random splits.
- **Faithfulness.** It is measured on the predicted-class probability (`OASIS_FAITH_TARGET=predicted`). The faithfulness correlation of occlusion is excluded because it is 1 by construction (circular), so it is not used in S.
- **Observed features only.** All rank-based metrics (agreement, sanity similarity) are computed over each patient's observed features by default (`OASIS_OBSERVED_ONLY=1`). `structural_zero_effect.py` reports both the observed-only and the all-features values.
- **Landmark design.** `OASIS_LABEL_MODE=landmark` uses group-specific cut-offs: for progressors, the last input visit is at least one year before the first dementia visit (`OASIS_POS_MIN_GAP_YEARS`, default 1.0); for stable participants, the window ends three years before their last visit.

---

## Citation

```bibtex
@article{jafaribarani2026triax,
  title   = {{TriAx}: A Three-Axis Explanation Audit Showing that Agreement Does Not Certify Trust in Dementia Prognosis},
  author  = {Jafari Barani, Milad and Espa{\~n}a-Lopera, Juan C. and Garc{\'i}a-D{\'i}az, Vicente and N{\'u}{\~n}ez-Valdez, Edward Rolando},
  year    = {2026},
  note    = {Manuscript under submission}
}

@misc{jafaribarani2026code,
  author       = {Jafari Barani, Milad and Espa{\~n}a-Lopera, Juan C. and Garc{\'i}a-D{\'i}az, Vicente and N{\'u}{\~n}ez-Valdez, Edward Rolando},
  title        = {oasis3\_prognosis: analysis code of the {TriAx} paper},
  howpublished = {Zenodo},
  note         = {Version v2.6-hiss},
  year         = {2026},
  doi          = {10.5281/zenodo.23975368}
}
```

## License

MIT License; see [LICENSE](LICENSE).

## Acknowledgements

This project has received funding from the European Union's Horizon Europe research and innovation program under the Marie Skłodowska-Curie grant agreement No. 101168344. Data were provided by OASIS-3 (Open Access Series of Imaging Studies).
