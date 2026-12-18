"""
Release v2.2 (2026-10-17) | this file last changed in v2.2
rebuild_features.py — File 0/N  [v2.2]
==================================================================
Builds the model input data from the integrated drop-in file and the raw UDS forms.

[v2.2] Source: oasis3_integrated_v2_dropin.csv (integration with a ±60-day window on the
backbone of the CDR visits). All its features were reproduced from the raw forms and confirmed 100%.
In version v2.1 the source was integrated_data.csv (exact-day matching).

Rules:
  - Rows without a CDR label are removed (one broken row: OAS30753, day −39520, negative age).
  - MMSE : rename of Memory_Score (equal to the MMSE of form B4).
  - FAQ  : from the same B7 record that the drop-in selected in the ±60-day window; valid items 0..3,
           if at least FAQ_MIN_VALID items are valid, FAQ = mean × 10 (prorating), otherwise NaN.
           (The drop-in had counted the codes 8/9 as zero; this match is checked before the replacement.)
  - GDS  : the drop-in value (= total GDS of form B6); if NOGDS == 1 (not administered) → NaN.
  All other columns stay unchanged.

Run:
    python rebuild_features.py data/integrated_data_dropin.csv data/raw data/integrated_data_rebuilt.csv
where data/raw holds functional_assessment_faq_B7.csv and OASIS3_UDSb6_gds.csv.
The report is saved next to the output with the suffix _report.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

KEY = ["OASISID", "days_to_visit"]
FAQ_FILE = "functional_assessment_faq_B7.csv"
GDS_FILE = "OASIS3_UDSb6_gds.csv"
FAQ_ITEMS = ["BILLS", "TAXES", "SHOPPING", "GAMES", "STOVE",
             "MEALPREP", "EVENTS", "PAYATTN", "REMDATES", "TRAVEL"]
FAQ_MIN_VALID = 7
WINDOW_DAYS = 60   # the same window used to build the drop-in


def match_form(df: pd.DataFrame, form: pd.DataFrame, cols: list) -> pd.DataFrame:
    """[v2.2] For each visit in df, the nearest form record in the ±WINDOW_DAYS-day window (same method as the drop-in)."""
    f = form[KEY + cols].dropna(subset=cols, how="all").rename(columns={"days_to_visit": "form_day"})
    left = df[KEY].reset_index().sort_values("days_to_visit")
    m = pd.merge_asof(left, f.sort_values("form_day"), left_on="days_to_visit", right_on="form_day",
                      by="OASISID", direction="nearest", tolerance=WINDOW_DAYS)
    return m.set_index("index").sort_index()


def rebuild(csv_path: str, raw_dir: str, out_path: str) -> dict:
    df = pd.read_csv(csv_path, low_memory=False)
    assert not df.duplicated(KEY).any(), "The key (OASISID, days_to_visit) is not unique"
    report = {"version": "v2.2", "input": os.path.basename(csv_path), "n_rows_input": len(df)}

    # --- Rows without a CDR label
    bad = df["Label"].isna()
    report["dropped_rows_without_label"] = df.loc[bad, KEY + ["Age"]].to_dict("records")
    df = df.loc[~bad].reset_index(drop=True)
    n = len(df)
    report["n_rows_output"] = n

    # --- MMSE: rename only
    df = df.rename(columns={"Memory_Score": "MMSE"})

    # --- FAQ: prorating on the same B7 record that the drop-in selected
    b7 = match_form(df, pd.read_csv(os.path.join(raw_dir, FAQ_FILE)), FAQ_ITEMS)
    items = b7[FAQ_ITEMS].where(b7[FAQ_ITEMS].isin([0, 1, 2, 3]))
    n_valid = items.notna().sum(axis=1)
    matched = b7[FAQ_ITEMS].notna().any(axis=1)
    valid_sum = items.sum(axis=1, min_count=1).where(matched)   # all items 8/9 → NaN (as in the drop-in)
    old = df["FAQ_Score"]
    same = old.notna() == valid_sum.notna()
    agree = np.isclose(old[old.notna() & valid_sum.notna()], valid_sum[old.notna() & valid_sum.notna()])
    assert same.all() and agree.all(), "The recovered B7 record does not match the FAQ of the drop-in file"
    new = (items.mean(axis=1) * 10).where(n_valid >= FAQ_MIN_VALID)
    report["FAQ"] = {
        "rule": f"mean of valid items (0-3) x 10 if >= {FAQ_MIN_VALID}/10 valid; record = drop-in's +/-{WINDOW_DAYS}-day B7 match",
        "check_dropin_equals_valid_item_sum_of_same_record": True,
        "old_present": int(old.notna().sum()),
        "new_present": int(new.notna().sum()),
        "unchanged": int((old.notna() & new.notna() & np.isclose(old, new)).sum()),
        "changed": int((old.notna() & new.notna() & ~np.isclose(old, new)).sum()),
        "lost_too_few_valid_items": int((old.notna() & new.isna()).sum()),
    }
    df["FAQ_Score"] = new.values

    # --- GDS: the drop-in value, unless the form was not administered
    b6 = match_form(df, pd.read_csv(os.path.join(raw_dir, GDS_FILE)), ["GDS", "NOGDS"])
    old = df["GDS_Total"]
    both = old.notna() & b6["GDS"].notna()
    assert (old.notna() == b6["GDS"].notna()).all() and np.isclose(old[both], b6["GDS"][both]).all(), \
        "The GDS of the drop-in file does not match the B6 record"
    new = old.where(b6["NOGDS"] != 1).where(old.between(0, 15))
    report["GDS"] = {
        "rule": f"drop-in value (= B6 GDS total of the +/-{WINDOW_DAYS}-day match); NaN if NOGDS == 1",
        "check_dropin_equals_B6_total": True,
        "old_present": int(old.notna().sum()),
        "new_present": int(new.notna().sum()),
        "lost_not_administered": int((old.notna() & new.isna()).sum()),
    }
    df["GDS_Total"] = new.values

    assert len(df) == n
    df.to_csv(out_path, index=False)
    report["output"] = os.path.basename(out_path)
    with open(os.path.splitext(out_path)[0] + "_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_dropin.csv")
    raw = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "raw")
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join("data", "integrated_data_rebuilt.csv")
    print(json.dumps(rebuild(csv, raw, out), indent=2))
