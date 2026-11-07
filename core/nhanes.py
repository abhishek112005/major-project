"""Build the NHANES analysis table: adults, schema features, and the three labels.

Variable names were checked against the 2021-2023 (_L) files.
Renal markers (LBXSCR, URDACT) are used ONLY to make the CKD label, never as features.
"""
import numpy as np
import pandas as pd

from core.labels import clean_codes, egfr_ckdepi_2021, label_ckd, label_cvd, label_dm


def _mean_of(df, cols):
    """Mean of the available readings (NaN if none)."""
    return df[cols].mean(axis=1, skipna=True)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Schema features from raw NHANES columns (see core/features.py)."""
    f = pd.DataFrame(index=raw.index)
    f["age"] = raw["RIDAGEYR"]
    f["sex"] = (raw["RIAGENDR"] == 2).astype(float)  # 1 = female
    f["bmi"] = raw["BMXBMI"]
    f["sbp"] = _mean_of(raw, ["BPXOSY1", "BPXOSY2", "BPXOSY3"])
    f["dbp"] = _mean_of(raw, ["BPXODI1", "BPXODI2", "BPXODI3"])
    f["hba1c"] = raw["LBXGH"]
    f["glucose"] = raw["LBXGLU"]
    f["total_chol"] = raw["LBXTC"]
    f["hdl"] = raw["LBDHDD"]
    f["smoking_status"] = _smoking(raw)
    bp = clean_codes(raw["BPQ020"])
    f["hypertension_dx"] = bp.map({1: 1.0, 2: 0.0})
    return f


def _smoking(raw: pd.DataFrame) -> pd.Series:
    """0 never (<100 cigarettes), 1 former, 2 current (smokes every day / some days)."""
    ever = clean_codes(raw["SMQ020"])
    now = clean_codes(raw["SMQ040"])
    out = pd.Series(np.nan, index=raw.index)
    out[ever == 2] = 0.0
    out[(ever == 1) & (now == 3)] = 1.0
    out[(ever == 1) & now.isin([1, 2])] = 2.0
    return out


def build_labels(raw: pd.DataFrame, feats: pd.DataFrame, dm_mode: str = "diagnosed_only") -> pd.DataFrame:
    """cvd / dm / ckd columns (NaN = missing). Also returns egfr and uacr for reporting only."""
    egfr = pd.Series(egfr_ckdepi_2021(raw["LBXSCR"], raw["RIDAGEYR"], raw["RIAGENDR"] == 2), index=raw.index)
    egfr[raw["LBXSCR"].isna()] = np.nan
    uacr = raw["URDACT"]  # mg/g
    dm_in = pd.DataFrame({"DIQ010": raw["DIQ010"], "hba1c": feats["hba1c"], "glucose": feats["glucose"]})
    return pd.DataFrame({"cvd": label_cvd(raw), "dm": label_dm(dm_in, dm_mode),
                         "ckd": label_ckd(egfr, uacr)}, index=raw.index)


def build_table(raw: pd.DataFrame, adult_min_age=18, dm_mode="diagnosed_only") -> pd.DataFrame:
    """One row per SEQN: SEQN + features + labels, adults only."""
    raw = raw[raw["RIDAGEYR"] >= adult_min_age].drop_duplicates("SEQN").reset_index(drop=True)
    feats = build_features(raw)
    labs = build_labels(raw, feats, dm_mode)
    return pd.concat([raw[["SEQN"]], feats, labs], axis=1)


def missing_report(table: pd.DataFrame) -> pd.DataFrame:
    """Class balance and missing counts per disease."""
    rows = []
    for d in ("cvd", "dm", "ckd"):
        s = table[d]
        rows.append({"disease": d, "n_total": len(s), "n_missing": int(s.isna().sum()),
                     "n_pos": int((s == 1).sum()), "n_neg": int((s == 0).sum()),
                     "pos_rate": float((s == 1).sum() / max(s.notna().sum(), 1))})
    return pd.DataFrame(rows)
