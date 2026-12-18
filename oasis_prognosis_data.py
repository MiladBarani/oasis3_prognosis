"""
Release v2.2 (2026-10-17) | this file last changed in v2.1
oasis_prognosis_data.py — File 1/N
==================================================================
Leakage-free data module for the "prediction of progression to dementia" problem on OASIS-3.

This module replaces oasis3_loader.py and solves three problems at the same time:
  - imputation leakage   → no statistic is computed on the whole data set.
  - severe missingness   → mask and time-delta are produced for GRU-D;
                           imputation only inside the fold and only with train statistics.
  - conceptual framework → prognosis label (future), not concurrent classification.

Outcome definition (binary), the approved design:
  Population: patients without dementia at the start (Label != 2 at the start).
  Positive  : reach dementia during follow-up (Label == 2).
              Input = only the visits "before" the first dementia visit.
  Negative  : never reach dementia, with at least NEG_MIN_FU_YEARS years of follow-up.

Main output: a PrognosisDataset object that holds the following tensors
  values : (N, T, F)  raw values: np.nan where missing, 0 in padding
  mask   : (N, T, F)  1 if the value is observed, 0 if missing/padding   (for GRU-D)
  delta  : (N, T, F)  time (days) since the last observation of the same feature   (for GRU-D)
  seqlen : (N,)       number of valid visits of each patient
  y      : (N,)       0 = stable, 1 = progression to dementia
  pid    : (N,)       patient identifier

Important note about leakage:
  This module does no global imputation/scaling.
  For models that need a complete numeric input (BiLSTM/Transformer),
  use the LeakFreeImputerScaler class, which is fit only on train.
  GRU-D needs no imputation at all (it uses mask+delta).
  LightGBM also handles NaN natively.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ==================================================================
# Configuration: everything can be changed here
# ==================================================================

# Feature columns (22 features; CDRTOT/CDRSUM/Label/ID are removed).
# PARKSIGN (98% missing) is removed from the start.
FEATURE_COLS: List[str] = [
    "MMSE", "LOGIMEM", "ANIMALS", "VEG", "digfor", "digback",
    "GDS_Total", "NPI_Apathy", "BEAPATHY", "GAITDIS", "FAQ_Score",
    "Gender", "Education", "APOE_risk", "Age", "SES",
    "HEIGHT", "WEIGHT", "BPSYS", "BPDIAS", "MOMDEM", "DADDEM",
]

ID_COL = "OASISID"
TIME_COL = "days_to_visit"
LABEL_COL = "Label"            # 0=Normal, 1=MCI, 2=Dementia (derived from CDRTOT)
DEMENTIA_LABEL = 2

SENTINEL_VALUES = [999, 999.0]

# [v2] Cleaning based on the valid range of each feature.
# In the earlier version only 999 was removed, and the NACC/UDS "unknown/not assessed" codes
# (9 in binary items, 88.8/99/9999 in height, 888 in weight/blood pressure, and impossible values)
# entered the model as real values with mask=1.
# [v2.1] FAQ and GDS are no longer read from the integrated CSV; rebuild_features.py rebuilds them from
# the UDS item-level forms (B7 and B6) and renames Memory_Score to MMSE.
# The ranges below are only a safeguard.
BINARY_COLS = ["NPI_Apathy", "BEAPATHY", "GAITDIS", "MOMDEM", "DADDEM"]
VALID_RANGES: Dict[str, Tuple[float, float]] = {
    "MMSE": (0, 30),
    "LOGIMEM": (0, 25),
    "ANIMALS": (0, 77),
    "VEG": (0, 77),
    "digfor": (0, 12),
    "digback": (0, 12),
    "GDS_Total": (0, 15),
    "FAQ_Score": (0, 30),
    "Education": (0, 30),
    "Age": (18, 110),
    "SES": (1, 5),
    "HEIGHT": (48, 84),          # inches
    "WEIGHT": (70, 400),         # pounds
    "BPSYS": (60, 260),
    "BPDIAS": (30, 150),
}

# Problem-definition parameters
MAX_VISITS = 20               # maximum sequence length (the last visits are kept)
MIN_INPUT_VISITS = 2          # minimum number of input visits needed
NEG_MIN_FU_YEARS = 3.0        # negatives must be followed for at least this long without progression
DAYS_PER_YEAR = 365.25

# [v2] Label-definition mode (through the environment variable OASIS_LABEL_MODE):
#   "paper"    : paper design: positive: all visits before the first dementia;
#                negative: all visits (follow-up ≥ 3 years is inside the input window).
#   "landmark" : design with a real prediction horizon:
#                negative: input = visits up to (last visit − NEG_MIN_FU_YEARS),
#                      that is, ≥ 3 years of dementia-free follow-up "after" the input window;
#                positive: input = visits at least POS_MIN_GAP_YEARS before the first dementia.
import os
LABEL_MODE = os.environ.get("OASIS_LABEL_MODE", "paper").strip().lower()
assert LABEL_MODE in ("paper", "landmark"), f"Invalid OASIS_LABEL_MODE: {LABEL_MODE}"
POS_MIN_GAP_YEARS = float(os.environ.get("OASIS_POS_MIN_GAP_YEARS", "1.0"))


# ==================================================================
# Output structure
# ==================================================================

@dataclass
class PrognosisDataset:
    values: np.ndarray          # (N, T, F) raw, nan where missing, 0 in padding
    mask: np.ndarray            # (N, T, F) 1=observed
    delta: np.ndarray           # (N, T, F) days since the last observation
    seqlen: np.ndarray          # (N,)
    y: np.ndarray               # (N,)
    pid: np.ndarray             # (N,)
    feature_names: List[str] = field(default_factory=lambda: list(FEATURE_COLS))
    # [v2] Time of each visit (years from the first visit of the window), 0 in padding; for the time-normalized slope
    t_years: Optional[np.ndarray] = None   # (N, T)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> "PrognosisDataset":
        return PrognosisDataset(
            values=self.values[idx], mask=self.mask[idx], delta=self.delta[idx],
            seqlen=self.seqlen[idx], y=self.y[idx], pid=self.pid[idx],
            feature_names=list(self.feature_names),
            t_years=None if self.t_years is None else self.t_years[idx],
        )

    def summary(self) -> str:
        n = len(self.y)
        pos = int(self.y.sum())
        return (f"PrognosisDataset: N={n}  pos={pos} ({100*pos/n:.1f}%)  "
                f"neg={n-pos}  shape={self.values.shape}  "
                f"median_seqlen={int(np.median(self.seqlen))}")


# ==================================================================
# Loading and initial cleaning
# ==================================================================

def _encode_apoe(val) -> float:
    # [v2] Missing/unknown genotype → NaN (before, it was −1 with mask=1)
    if pd.isna(val):
        return np.nan
    code = int(val)
    if code in (22, 23, 33):
        return 0.0
    if code in (24, 34):
        return 1.0
    if code == 44:
        return 2.0
    return np.nan


def clean_values(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """[v2] Sentinel codes and out-of-range values → NaN."""
    report = {}
    for c in BINARY_COLS:
        if c in df.columns:
            bad = df[c].notna() & ~df[c].isin([0, 1])
            report[c] = int(bad.sum())
            df.loc[bad, c] = np.nan
    for c, (lo, hi) in VALID_RANGES.items():
        if c in df.columns:
            bad = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
            report[c] = int(bad.sum())
            df.loc[bad, c] = np.nan
    if verbose:
        print("  [clean] invalid values → NaN: " +
              ", ".join(f"{k}={v}" for k, v in report.items() if v))
    return df


def load_raw(csv_path: str, verbose: bool = False) -> pd.DataFrame:
    """Read the CSV and do the initial cleaning, without any imputation."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()

    # sentinel 999 → NaN
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].replace(SENTINEL_VALUES, np.nan)
    df = clean_values(df, verbose=verbose)

    # Encode the demographics
    if "APOE_risk" in df.columns:
        df["APOE_risk"] = df["APOE_risk"].apply(_encode_apoe)
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].map({1: 0, 2: 1})

    df = df.sort_values([ID_COL, TIME_COL]).reset_index(drop=True)
    return df


# ==================================================================
# Build the prognosis label and select the input visits
# ==================================================================

def _label_and_window(patient_df: pd.DataFrame) -> Optional[Tuple[int, pd.DataFrame]]:
    """
    Output: (y, input_visits_df), or None if the patient is not eligible.

    Logic:
      - If the patient has dementia from the start → excluded (None).
      - If the patient reaches dementia → y=1, input = visits before the first dementia.
      - If the patient never reaches it and has enough follow-up → y=0, input = all visits.
      - Otherwise → None.
    """
    labels = patient_df[LABEL_COL].values
    days = patient_df[TIME_COL].values

    if np.isnan(labels[0]) or labels[0] >= DEMENTIA_LABEL:
        return None

    dem_idx = np.where(labels >= DEMENTIA_LABEL)[0]

    if len(dem_idx) > 0:
        first_dem = int(dem_idx[0])
        if LABEL_MODE == "landmark":
            cutoff = days[first_dem] - POS_MIN_GAP_YEARS * DAYS_PER_YEAR
            window = patient_df.iloc[:first_dem][days[:first_dem] <= cutoff]
        else:
            window = patient_df.iloc[:first_dem]          # before the first dementia
        if len(window) >= MIN_INPUT_VISITS:
            return 1, window
        return None
    else:
        fu_years = (days[-1] - days[0]) / DAYS_PER_YEAR
        if LABEL_MODE == "landmark":
            # Input only up to the point after which at least NEG_MIN_FU_YEARS of follow-up exists
            cutoff = days[-1] - NEG_MIN_FU_YEARS * DAYS_PER_YEAR
            window = patient_df[days <= cutoff]
            if len(window) >= MIN_INPUT_VISITS:
                return 0, window
            return None
        if fu_years >= NEG_MIN_FU_YEARS and len(patient_df) >= MIN_INPUT_VISITS:
            return 0, patient_df
        return None


# ==================================================================
# Build the values / mask / delta tensors for one patient
# ==================================================================

def _build_patient_tensors(window: pd.DataFrame
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Build (values, mask, delta) for the visits of one patient, then pre-pad to MAX_VISITS.

    delta as in Che et al. 2018 (GRU-D):
      delta[0]   = 0
      delta[t]   = (s_t - s_{t-1})                        if the feature was observed at t-1
                 = (s_t - s_{t-1}) + delta[t-1]           if it was missing at t-1
    """
    vals = window[FEATURE_COLS].values.astype(np.float64)   # (v, F) with nan
    days = window[TIME_COL].values.astype(np.float64)       # (v,)
    v, F = vals.shape

    mask = (~np.isnan(vals)).astype(np.float64)             # 1=observed

    # Compute delta on the real visits
    delta = np.zeros((v, F), dtype=np.float64)
    for t in range(1, v):
        gap = days[t] - days[t - 1]
        # If observed at the previous step → only the gap; otherwise gap + previous delta
        delta[t] = gap + np.where(mask[t - 1] == 0, delta[t - 1], 0.0)

    # Keep the last MAX_VISITS visits (newer visits matter more)
    t_years = (days - days[0]) / DAYS_PER_YEAR
    if v > MAX_VISITS:
        vals, mask, delta = vals[-MAX_VISITS:], mask[-MAX_VISITS:], delta[-MAX_VISITS:]
        t_years = t_years[-MAX_VISITS:]
        v = MAX_VISITS

    seqlen = v

    # Pre-padding at the start up to the fixed length MAX_VISITS
    if v < MAX_VISITS:
        pad = MAX_VISITS - v
        vals = np.vstack([np.zeros((pad, F)), vals])
        mask = np.vstack([np.zeros((pad, F)), mask])
        delta = np.vstack([np.zeros((pad, F)), delta])
        t_years = np.concatenate([np.zeros(pad), t_years])

    return vals, mask, delta, seqlen, t_years


# ==================================================================
# Main dataset-building function
# ==================================================================

def build_prognosis_dataset(csv_path: str, verbose: bool = True) -> PrognosisDataset:
    df = load_raw(csv_path, verbose=verbose)

    values_list, mask_list, delta_list = [], [], []
    seqlen_list, y_list, pid_list, t_list = [], [], [], []

    n_total = df[ID_COL].nunique()
    n_baseline_dem = 0
    n_short = 0

    for pid, pdf in df.groupby(ID_COL, sort=False):
        pdf = pdf.reset_index(drop=True)
        if len(pdf) < MIN_INPUT_VISITS:
            n_short += 1
            continue

        res = _label_and_window(pdf)
        if res is None:
            # Breakdown of the exclusion reason (for reporting only)
            if not np.isnan(pdf[LABEL_COL].values[0]) and pdf[LABEL_COL].values[0] >= DEMENTIA_LABEL:
                n_baseline_dem += 1
            continue

        y, window = res
        vals, mask, delta, seqlen, t_years = _build_patient_tensors(window)
        t_list.append(t_years)

        values_list.append(vals)
        mask_list.append(mask)
        delta_list.append(delta)
        seqlen_list.append(seqlen)
        y_list.append(y)
        pid_list.append(pid)

    # nan in padding is set to 0 (mask=0 there); nan in real visits stays
    values = np.array(values_list)
    mask = np.array(mask_list)
    # In padding positions, values may be 0 and mask=0: OK.
    # In real missing positions, values=nan and mask=0.

    ds = PrognosisDataset(
        values=values,
        mask=mask,
        delta=np.array(delta_list),
        seqlen=np.array(seqlen_list, dtype=np.int64),
        y=np.array(y_list, dtype=np.int64),
        pid=np.array(pid_list, dtype=object),
        feature_names=list(FEATURE_COLS),
        t_years=np.array(t_list),
    )

    if verbose:
        print("=" * 64)
        print("Building the prognosis dataset (progression to dementia)")
        print("=" * 64)
        print(f"  Label mode (OASIS_LABEL_MODE): {LABEL_MODE}")
        print(f"  All patients in the CSV          : {n_total}")
        print(f"  Excluded (dementia at the start) : {n_baseline_dem}")
        print(f"  Excluded (too few visits)        : {n_short}")
        print(f"  {ds.summary()}")
        print("=" * 64)

    return ds


# ==================================================================
# Patient-level split (stratified): no patient overlap
# ==================================================================

def patient_level_split(ds: PrognosisDataset, test_size: float = 0.3,
                        random_state: int = 42
                        ) -> Tuple[PrognosisDataset, PrognosisDataset]:
    """Because each sample is one patient, an ordinary stratified split is enough (no patient leakage)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(ds))
    tr, te = train_test_split(idx, test_size=test_size, stratify=ds.y,
                              random_state=random_state)
    return ds.subset(tr), ds.subset(te)


# ==================================================================
# Leakage-free preprocessing for models that need a complete numeric input
# (BiLSTM, Transformer). GRU-D and LightGBM do not need it.
# ==================================================================

class LeakFreeImputerScaler:
    """
    Imputation + scaling that is fit only on train.
      fit(train_values, train_mask) → mean of each feature only from the observed train values
      transform():
        1. forward-fill within each patient (only past→present, no temporal leakage)
        2. fill the rest with the train mean
        3. standardize with (mean, std) from train
      Padding (mask=0 at the start of the sequence) always stays 0.
    """

    def __init__(self):
        self.feat_mean_: Optional[np.ndarray] = None
        self.scaler_mean_: Optional[np.ndarray] = None
        self.scaler_std_: Optional[np.ndarray] = None

    def fit(self, values: np.ndarray, mask: np.ndarray) -> "LeakFreeImputerScaler":
        N, T, F = values.shape
        flat_v = values.reshape(-1, F)
        flat_m = mask.reshape(-1, F).astype(bool)
        # Mean only over the truly observed values
        self.feat_mean_ = np.array([
            np.nanmean(flat_v[flat_m[:, f], f]) if flat_m[:, f].any() else 0.0
            for f in range(F)
        ])
        # [v2] Scaler statistics only from the observed train values (as in paper section 3.3);
        # before, they were computed on the imputed values (ffill + mean).
        self.scaler_mean_ = self.feat_mean_.copy()
        self.scaler_std_ = np.array([
            np.nanstd(flat_v[flat_m[:, f], f]) if flat_m[:, f].sum() > 1 else 1.0
            for f in range(F)
        ]) + 1e-8
        return self

    def _impute(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Within-patient ffill + fill with the train mean. Padding stays zero."""
        N, T, F = values.shape
        out = values.copy()
        for i in range(N):
            last = np.full(F, np.nan)
            for t in range(T):
                if mask[i, t].sum() == 0 and np.all(np.nan_to_num(values[i, t]) == 0):
                    continue  # probably padding: do not touch
                row = out[i, t]
                observed = mask[i, t].astype(bool)
                # ffill: fill the missing positions from the last valid value
                row = np.where(observed, row, last)
                out[i, t] = row
                # Update last only with observed values
                last = np.where(observed, values[i, t], last)
        # Every remaining nan → train mean
        nan_mask = np.isnan(out)
        if nan_mask.any():
            fill = np.broadcast_to(self.feat_mean_, out.shape)
            out = np.where(nan_mask, fill, out)
        return out

    def transform(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        assert self.feat_mean_ is not None, "Call fit first."
        imputed = self._impute(values, mask)
        scaled = (imputed - self.scaler_mean_) / self.scaler_std_
        # Keep padding at zero (positions where the whole timestep has mask=0)
        pad = (mask.sum(axis=2, keepdims=True) == 0)
        scaled = np.where(pad, 0.0, scaled)
        return scaled.astype(np.float32)

    def fit_transform(self, values, mask):
        return self.fit(values, mask).transform(values, mask)


# ==================================================================
# Quick test on real data
# ==================================================================

if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "integrated_data_rebuilt.csv")

    ds = build_prognosis_dataset(csv)
    tr, te = patient_level_split(ds, test_size=0.3, random_state=42)
    print(f"\nTrain: {tr.summary()}")
    print(f"Test : {te.summary()}")
    print(f"Train/test patient overlap: "
          f"{len(set(tr.pid) & set(te.pid))}")

    # Test of LeakFreeImputerScaler (fit only on train)
    imp = LeakFreeImputerScaler().fit(tr.values, tr.mask)
    Xtr = imp.transform(tr.values, tr.mask)
    Xte = imp.transform(te.values, te.mask)
    print(f"\nAfter leakage-free impute+scale:")
    print(f"  X_train: {Xtr.shape}  nan={np.isnan(Xtr).sum()}  "
          f"mean≈{Xtr[tr.mask.sum(2) > 0].mean():.3f}")
    print(f"  X_test : {Xte.shape}  nan={np.isnan(Xte).sum()}")
    print(f"  Mean/SD computed from train (not test) → no leakage ✅")
