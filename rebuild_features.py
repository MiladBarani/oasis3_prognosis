"""
Release v2.1 (2026-10-17) | this file last changed in v2.1
rebuild_features.py — File 0/N  [v2.1]
==================================================================
بازسازی ویژگی‌های FAQ و GDS از فرم‌های آیتمی UDS و تغییر نام Memory_Score به MMSE.

مشکل در integrated_data.csv (بررسی‌شده در برابر فرم‌های خام OASIS-3):
  - Memory_Score  دقیقاً برابر MMSE فرم B4 است (100٪ ویزیت‌ها) → فقط تغییر نام.
  - FAQ_Score     جمع سادهٔ ۱۰ آیتم B7، همراه با کدهای 8 (not applicable) و 9 (unknown).
  - GDS_Total     برابر GDS کل فرم B6 «به‌علاوهٔ» جمع ۱۵ آیتم — یعنی تقریباً دوبار شمرده شده.

قواعد بازسازی:
  - MMSE : همان مقدار Memory_Score.
  - FAQ  : آیتم‌های معتبر 0..3؛ اگر حداقل FAQ_MIN_VALID آیتم معتبر باشد،
           FAQ = میانگین آیتم‌های معتبر × 10 (prorating)، وگرنه NaN.
  - GDS  : مقدار GDS کل ثبت‌شده در فرم B6؛ اگر NOGDS == 1 (اجرا نشده) → NaN.
  ویزیت‌هایی که در فرم خام ردیف متناظر ندارند → NaN (مقدار قابل‌تأیید نیست).
اتصال با کلید (OASISID, days_to_visit). بقیهٔ ستون‌ها دست‌نخورده می‌مانند.

اجرا:
    python rebuild_features.py data/integrated_data.csv data/raw data/integrated_data_rebuilt.csv
که data/raw شامل functional_assessment_faq_B7.csv و OASIS3_UDSb6_gds.csv است.
گزارش در کنار خروجی با پسوند .json ذخیره می‌شود.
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


def rebuild(csv_path: str, raw_dir: str, out_path: str) -> dict:
    df = pd.read_csv(csv_path, low_memory=False)
    n = len(df)
    assert not df.duplicated(KEY).any(), "کلید (OASISID, days_to_visit) یکتا نیست"
    report = {"input": os.path.basename(csv_path), "n_visits": n}

    # --- MMSE: فقط تغییر نام
    df = df.rename(columns={"Memory_Score": "MMSE"})

    # --- FAQ: prorating روی آیتم‌های معتبر
    b7 = pd.read_csv(os.path.join(raw_dir, FAQ_FILE)).drop_duplicates(KEY)
    items = b7[FAQ_ITEMS].where(b7[FAQ_ITEMS].isin([0, 1, 2, 3]))
    n_valid = items.notna().sum(axis=1)
    b7["FAQ_new"] = np.where(n_valid >= FAQ_MIN_VALID, items.mean(axis=1) * 10, np.nan)
    b7["FAQ_n_valid"] = n_valid
    m = df[KEY + ["FAQ_Score"]].merge(b7[KEY + ["FAQ_new", "FAQ_n_valid"]], on=KEY, how="left")
    old, new = m["FAQ_Score"], m["FAQ_new"]
    report["FAQ"] = {
        "rule": f"mean of valid items (0-3) x 10 if >= {FAQ_MIN_VALID}/10 valid",
        "old_present": int(old.notna().sum()),
        "new_present": int(new.notna().sum()),
        "unchanged": int((old.notna() & new.notna() & np.isclose(old, new)).sum()),
        "changed": int((old.notna() & new.notna() & ~np.isclose(old, new)).sum()),
        "old_out_of_range_gt30": int((old > 30).sum()),
        "lost_no_raw_row": int((old.notna() & m["FAQ_n_valid"].isna()).sum()),
        "lost_too_few_valid_items": int((old.notna() & m["FAQ_n_valid"].notna() & new.isna()).sum()),
    }
    df["FAQ_Score"] = new.values

    # --- GDS: کل ثبت‌شده در فرم B6
    b6 = pd.read_csv(os.path.join(raw_dir, GDS_FILE)).drop_duplicates(KEY)
    b6["GDS_new"] = b6["GDS"].where(b6["NOGDS"] != 1)
    b6["GDS_new"] = b6["GDS_new"].where(b6["GDS_new"].between(0, 15))
    m = df[KEY + ["GDS_Total"]].merge(b6[KEY + ["GDS_new", "GDS"]], on=KEY, how="left")
    old, new = m["GDS_Total"], m["GDS_new"]
    report["GDS"] = {
        "rule": "UDS B6 GDS total; NaN if NOGDS == 1",
        "old_present": int(old.notna().sum()),
        "new_present": int(new.notna().sum()),
        "unchanged": int((old.notna() & new.notna() & np.isclose(old, new)).sum()),
        "changed": int((old.notna() & new.notna() & ~np.isclose(old, new)).sum()),
        "old_out_of_range_gt15": int((old > 15).sum()),
        "lost_no_raw_row": int((old.notna() & m["GDS"].isna()).sum()),
        "lost_not_administered": int((m["GDS"].notna() & new.isna()).sum()),
    }
    df["GDS_Total"] = new.values

    assert len(df) == n
    df.to_csv(out_path, index=False)
    report["output"] = os.path.basename(out_path)
    with open(os.path.splitext(out_path)[0] + "_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data.csv")
    raw = sys.argv[2] if len(sys.argv) > 2 else os.path.join("data", "raw")
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join("data", "integrated_data_rebuilt.csv")
    print(json.dumps(rebuild(csv, raw, out), indent=2))
