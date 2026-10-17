# Leakage-Free Dementia-Progression Prognosis and Multi-Dimensional XAI Validation on OASIS-3

> **Version 2.0.** This release corrects several errors in v1 (GRU-D decay initialization, data cleaning,
> structural-zero correction in the explanation audit, faithfulness target, Keras 3 seeding, …) and re-runs the full
> pipeline. See [CHANGES_v2.md](CHANGES_v2.md) for the complete list. The v1 code remains available under the tag `v1.0`.
>
> **Version 2.1** rebuilds the FAQ and GDS totals from the item-level UDS forms (the integrated file had summed item
> codes 8/9 into the FAQ and counted the GDS twice) and renames `Memory_Score` to `MMSE`.
>
> **Version 2.2** switches the input to an integration that attaches each form to the nearest CDR visit within ±60 days
> (cognitive tests are rarely given on the CDR day), which reduces missingness from 33% to 21% of input cells. Every
> feature was verified against the raw forms. The models and analyses are unchanged.

A reproducible pipeline for predicting **progression to dementia** in longitudinal clinical data, paired with a rigorous, multi-axis framework for **validating** the explanations rather than merely computing them. Built on the OASIS-3 cohort.

The project has two tightly linked goals:

1. **A leakage-controlled prognostic benchmark** — predict whether a baseline non-demented participant will progress to dementia, using patient-level splitting, fold-internal preprocessing, and explicit removal of the label-defining CDR variables from the inputs.
2. **An explanation-audit framework** — for the deep model (GRU-D), jointly quantify cross-method *agreement*, model dependence (*sanity*), and prediction impact (*faithfulness*), and surface the tension between them.

---

## Key findings

Numbers are from v2.2 (input data integrated with ±60-day matching; FAQ prorated, GDS from the form total).

- **A strong tabular model matches or slightly exceeds time-aware deep models.** On the held-out test set, LightGBM reaches ROC-AUC 0.943, GRU-D 0.922 (0.927 ± 0.018 over 20 seeds) and a Transformer 0.892. LightGBM exceeds GRU-D by a small margin (paired bootstrap, +0.022, p = 0.044; not significant under the landmark design); both exceed the Transformer.
- **Sanity and faithfulness rank the methods in opposite directions.** Saliency and SmoothGrad pass the Adebayo-style sanity check (similarity ≈ 0) but are the least faithful; occlusion and Integrated Gradients are the most faithful but only weakly model-dependent. The two rankings correlate at ρ = −0.60 on the representative model, negative in 100% of bootstrap resamples and in 20 of 20 retrained models (mean −0.58). High cross-method agreement therefore does **not** certify trustworthiness.
- **Missing data manufactures agreement.** Features never measured for a patient receive zero attribution from every method and every model. Counting these structural zeros raises cross-method agreement from 0.684 to 0.761 (from 0.69 to 0.85 with a stricter same-day integration that leaves more cells missing). All rank correlations are therefore computed over each patient's observed features only.
- **Missingness carries some signal.** Removing the missing-rate columns and the missing-entry pattern costs LightGBM about 0.029 ROC-AUC (0.046 when the window-length and annualized-change columns are removed as well); the window-length shortcut contributes only ≈ 0.005.
- **The findings survive a landmark design.** With at least one year between the input window and diagnosis (`OASIS_LABEL_MODE=landmark`), discrimination is unchanged (LightGBM 0.952, GRU-D 0.939) and the sanity–faithfulness inversion holds in 99.9% of bootstrap resamples and in 20 of 20 retrained models.

---

## Repository structure

The scripts are numbered by execution stage. Each writes its outputs to `results/` (git-ignored) and is designed to run standalone from the project root.

| Stage | Script | Role |
|------|--------|------|
| 0 | `rebuild_features.py` | Drops visits without a CDR label, recomputes FAQ (prorated) and checks GDS against the item-level UDS forms (B7, B6) using the same ±60-day match, renames `Memory_Score` to `MMSE`, and writes `data/integrated_data_rebuilt.csv` with a JSON report. |
| 1 | `oasis_prognosis_data.py` | Leakage-free data module: builds the longitudinal tensor (values, mask, time deltas), defines the progression label, and provides patient-level splitting and a leak-free imputer/scaler. **All other scripts import from this.** |
| 2 | `lgbm_baseline.py` | Strong LightGBM baseline on per-patient aggregated features (last / mean / slope / missing-rate). Native NaN handling — no imputation, no leakage. Repeated stratified CV + bootstrap CIs. |
| 3 | `grud_model.py` | The main deep model: a GRU-D cell (Che et al., 2018) modelling missingness, irregular time, and recurrence directly in the architecture. Observed-only standardization; CV + test evaluation. |
| 4 | `transformer_ablation.py` | A small Transformer ablation using leak-free imputed inputs, to test whether extra attention-based capacity helps. |
| 5 | `xai_grud.py` | **Scientific core.** Five attribution methods on GRU-D (saliency, SmoothGrad, gradient×input, Integrated Gradients, occlusion); cross-method agreement; MC-dropout uncertainty; agreement-vs-uncertainty/correctness hypothesis test. |
| 6 | `sanity_grud.py` | Adebayo-style sanity checks: weight randomization (averaged over 5 re-inits), cascading randomization, and label-permutation. Lower similarity = more model-dependent = more trustworthy. |
| 7 | `faithfulness_grud.py` | Faithfulness metrics: deletion/insertion AOPC, comprehensiveness, sufficiency, and a faithfulness correlation (occlusion excluded as circular). |
| 8 | `multi_seed_experiment.py` | Repeats the full GRU-D experiment over K seeds (default 20) with means ± 95% CI, separating robust findings from single-split effects. |
| 9 | `treeshap_lgbm.py` | Exact TreeSHAP on LightGBM, aggregated to feature level, plus cross-model agreement with the GRU-D attributions. |
| 10 | `make_figures.py` | Main publication figures (300 DPI): model comparison, ROC/PR, agreement matrix, sanity, faithfulness, hypothesis, TreeSHAP, calibration. |
| 11 | `make_figures_extended.py` | Supplementary figures: CONSORT flow, per-feature missingness, swimmer plot, decision-curve analysis, SHAP beeswarm, temporal attribution profile. |
| 12 | `missingness_robustness.py` | Nested-feature ablation (full / no-missrate / no-leak / values-only / no-missing-info) over K seeds, isolating the marginal contribution of missingness and the sequence-length control. |

Two additional figure scripts accompany the paper:

- `make_paradox_figure.py` — the signature *sanity ↔ faithfulness* quadrant map.
- `clinical_metrics.py` — calibration (ECE, Brier) for all three models, decision-curve net benefit, and the combined calibration/DCA figure (`results/clinical_metrics.json`).
- `confusion_matrices.py` — confusion matrices for all three models on the shared test set.

---

## Data

This code targets the **OASIS-3** longitudinal cohort. The integrated CSV is expected at `data/integrated_data_dropin.csv` with one row per CDR visit (other forms attached to the nearest CDR visit within ±60 days) and columns including `OASISID`, `days_to_visit`, cognitive/clinical measures, and the `CDRTOT` / `Label` fields used to derive progression.

> **The dataset is not included in this repository.** OASIS-3 is released under a data-use agreement and cannot be redistributed. Request access at [OASIS-3](https://www.oasis-brains.org/) and place your integrated CSV (±60-day matching) at `data/integrated_data_dropin.csv`. Also copy two raw UDS forms from the OASIS-3 release into `data/raw/`: `functional_assessment_faq_B7.csv` and `OASIS3_UDSb6_gds.csv`; stage 0 uses them to rebuild the FAQ and GDS totals. The `data/` folder and all `*.csv` files are git-ignored.

The task is defined only over participants who are **non-demented at baseline**, have a minimum number of input visits, and a valid prediction window; the label is progression to dementia within the follow-up window. CDR-derived variables are deliberately excluded from the model inputs to prevent target leakage.

---

## Installation

```bash
# clone
git clone https://github.com/MiladBarani/oasis3_prognosis.git
cd oasis3_prognosis

# create an environment (example: venv)
python -m venv oasis3
# Windows:
.\oasis3\Scripts\Activate.ps1
# macOS/Linux:
source oasis3/bin/activate

# install
pip install -r requirements.txt
```

For an exact, pinned environment (recommended for reproduction) use `requirements_lock.txt` instead. Core dependencies: NumPy, pandas, scikit-learn, SciPy, TensorFlow/Keras 3, LightGBM, SHAP, matplotlib. Developed on Python 3.13.

---

## Reproducing the results

Run from the project root, passing the dataset path. The models must be trained (stages 2–4) before the explanation scripts (5–9) can load them.

```bash
python rebuild_features.py       data/integrated_data_dropin.csv data/raw data/integrated_data_rebuilt.csv
python oasis_prognosis_data.py   data/integrated_data_rebuilt.csv
python lgbm_baseline.py          data/integrated_data_rebuilt.csv
python grud_model.py             data/integrated_data_rebuilt.csv
python transformer_ablation.py   data/integrated_data_rebuilt.csv   # saves the Transformer used everywhere else
python xai_grud.py
python sanity_grud.py            data/integrated_data_rebuilt.csv
python faithfulness_grud.py
python triax_bootstrap.py
python treeshap_lgbm.py          data/integrated_data_rebuilt.csv
python confusion_consistent.py   data/integrated_data_rebuilt.csv   # confusion matrices + paired AUC comparison
python multi_seed_experiment.py  data/integrated_data_rebuilt.csv 20
python triax_multiseed.py        data/integrated_data_rebuilt.csv 20
python missingness_robustness.py data/integrated_data_rebuilt.csv 20
python make_figures.py
python make_figures_extended.py  data/integrated_data_rebuilt.csv
python make_paradox_figure.py
python clinical_metrics.py
```
(or simply `./run_all.ps1`). `confusion_matrices.py` is kept only as a helper library: it retrains the models and
its output does not match the saved models.

All numeric outputs are written as JSON/CSV under `results/`, and all figures as 300-DPI PNGs under `results/figures/`. Both folders are git-ignored and regenerated by the commands above.

> **Windows note:** if you hit a `UnicodeEncodeError` on the ✓ characters in console output, set `PYTHONIOENCODING=utf-8` in your shell before running.

---

## Reproducibility notes

- **Leakage control is the defining constraint.** Splitting is at the patient level; standardization, imputation, and feature statistics are fit on training data only; CDR-derived variables are excluded from inputs.
- **Multi-seed by default.** Headline GRU-D numbers are reported as mean ± 95% CI over 20 seeds; correlation findings report the number of seeds in which they remain significant.
- **Determinism.** All random sources are seeded with `keras.utils.set_random_seed` and op determinism is enabled, so a given seed reproduces the same model bit for bit (the seed-42 retrain is identical to the representative model). Different hardware or library versions may still change the last decimals.
- **Landmark sensitivity analysis.** Set `OASIS_LABEL_MODE=landmark` before running to use a design with a true prediction horizon, e.g. `$env:OASIS_LABEL_MODE="landmark"; ./run_all.ps1 -Out results_landmark`.

---

## Citation

If this code is useful in your work, please cite the accompanying paper (details to be added upon publication).

```bibtex
@article{placeholder,
  title   = {TriAx: A Three-Axis Explanation Audit Showing that Agreement Does Not Certify Trust in Dementia Prognosis},
  author  = {Jafari Barani M, Garcia-Diaz V, Nunez-Valdez ER, Espana Lopera JC},
  year    = {2026},
  note    = {Manuscript in preparation}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgements

Data provided by **OASIS-3** (Open Access Series of Imaging Studies). Attribution methods and validation protocols build on the work of Adebayo et al. (sanity checks) and Che et al. (GRU-D), among others cited in the manuscript.
