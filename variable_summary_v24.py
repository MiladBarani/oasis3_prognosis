"""
Release v2.4 (2026-10-29) | this file last changed in v2.4
variable_summary_v24.py: File 20/N  [v2.4, standalone, no training]
==================================================================
Review v2.4 item E5 (Edward): one table of the 22 input variables.

For each variable it stores the description, the source form, the valid range
used by the input guards (oasis_prognosis_data.VALID_RANGES / BINARY_COLS), the
unit, and the missingness inside the input windows of the eligible cohort,
computed exactly as make_figures_extended.s2_missingness (valid, non-padded
visits; 1 - observed rate). It also stores the share of participants for whom
the variable is never observed.

Input : data/integrated_data_rebuilt.csv (read only)
Output: results/xai/variable_summary.json (new; never overwritten)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from oasis_prognosis_data import (build_prognosis_dataset, VALID_RANGES, BINARY_COLS,
                                  FEATURE_COLS)

# description, source form (OASIS-3 UDS, see REPORT_v2.2.md section 2.2), unit
META = {
    "MMSE": ("Mini-Mental State Examination, total score", "B4", "points"),
    "LOGIMEM": ("Logical memory, immediate recall", "C1", "story units"),
    "ANIMALS": ("Category fluency, animals", "C1", "words"),
    "VEG": ("Category fluency, vegetables", "C1", "words"),
    "digfor": ("Digit span forward", "C1", "trials correct"),
    "digback": ("Digit span backward", "C1", "trials correct"),
    "GDS_Total": ("Geriatric Depression Scale (15 items), total recorded on the form", "B6", "points"),
    "NPI_Apathy": ("Apathy or indifference (Neuropsychiatric Inventory Questionnaire)", "B5", "present / absent"),
    "BEAPATHY": ("Apathy or withdrawal (clinician-judged behavioural symptom)", "B9", "present / absent"),
    "GAITDIS": ("Gait disorder (neurological examination)", "B8", "present / absent"),
    "FAQ_Score": ("Functional Activities Questionnaire, total (prorated over valid items)", "B7", "points"),
    "Gender": ("Sex", "Demographics", "binary"),
    "Education": ("Years of education", "Demographics", "years"),
    "APOE_risk": ("Number of APOE e4 alleles", "Genotype", "0 / 1 / 2"),
    "Age": ("Age at visit", "B4", "years"),
    "SES": ("Socioeconomic status", "Demographics", "level"),
    "HEIGHT": ("Height", "B1", "inches"),
    "WEIGHT": ("Weight", "B1", "pounds"),
    "BPSYS": ("Systolic blood pressure", "B1", "mmHg"),
    "BPDIAS": ("Diastolic blood pressure", "B1", "mmHg"),
    "MOMDEM": ("Maternal dementia history", "Demographics (subject level)", "yes / no"),
    "DADDEM": ("Paternal dementia history", "Demographics (subject level)", "yes / no"),
}


def run(csv=os.path.join("data", "integrated_data_rebuilt.csv"),
        dst=os.path.join("results", "xai", "variable_summary.json")):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists; refusing to overwrite")
    ds = build_prognosis_dataset(csv, verbose=False)
    feats = list(ds.feature_names)
    assert feats == list(FEATURE_COLS), "feature order differs from FEATURE_COLS"
    valid = ds.mask.sum(axis=2) > 0                       # non-padded visits (N, T)
    obs_rate = ds.mask[valid].mean(axis=0)                # (F,)
    never = (ds.mask.sum(axis=1) == 0).mean(axis=0)       # share of participants never observed
    out = {"cohort_n": int(ds.mask.shape[0]), "n_valid_visits": int(valid.sum()),
           "overall_missing_pct": float(100 * (1 - ds.mask[valid].mean())),
           "variables": []}
    for j, f in enumerate(feats):
        desc, form, unit = META[f]
        if f in BINARY_COLS:
            rng = "0 or 1"
        elif f == "APOE_risk":
            rng = "0 to 2"
        elif f == "Gender":
            rng = "binary"
        else:
            lo, hi = VALID_RANGES[f]
            rng = f"{lo:g} to {hi:g}"
        out["variables"].append({"name": f, "description": desc, "form": form, "unit": unit,
                                 "valid_range": rng,
                                 "missing_pct": float(100 * (1 - obs_rate[j])),
                                 "never_observed_pct": float(100 * never[j])})
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"cohort {out['cohort_n']}, overall missing {out['overall_missing_pct']:.1f}%")
    for v in out["variables"]:
        print(f"  {v['name']:11s} {v['missing_pct']:5.1f}%  never {v['never_observed_pct']:5.1f}%  {v['valid_range']}")
    print("saved:", dst)


if __name__ == "__main__":
    run()
