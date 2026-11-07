"""NHANES label logic and eGFR (CKD-EPI 2021, race-free).

All functions work on pandas Series/DataFrames. Missing labels are NaN.
"""
import numpy as np
import pandas as pd


def egfr_ckdepi_2021(scr_mg_dl, age, female):
    """eGFR in mL/min/1.73m2. scr in mg/dL; female is 1/0 (bool ok). Works on scalars or arrays."""
    scr = np.asarray(scr_mg_dl, dtype=float)
    age = np.asarray(age, dtype=float)
    female = np.asarray(female).astype(bool)
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    ratio = scr / k
    egfr = (142.0 * np.minimum(ratio, 1.0) ** a * np.maximum(ratio, 1.0) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))
    return egfr


def clean_codes(s: pd.Series) -> pd.Series:
    """NHANES codes 7 (refused) and 9 (don't know) become missing."""
    return s.where(~s.isin([7, 9]), np.nan)


def label_dm(df: pd.DataFrame, mode: str = "diagnosed_only") -> pd.Series:
    """DIQ010: 1 yes, 2 no. 'composite' also flags HbA1c>=6.5 or fasting glucose>=126."""
    diq = clean_codes(df["DIQ010"])
    out = pd.Series(np.nan, index=df.index)
    out[diq == 2] = 0.0
    out[diq == 1] = 1.0
    if mode == "composite":
        high = (df["hba1c"] >= 6.5) | (df["glucose"] >= 126)
        out[high.fillna(False)] = 1.0
    elif mode != "diagnosed_only":
        raise ValueError(f"unknown dm_label_mode: {mode}")
    return out


def label_ckd(egfr: pd.Series, uacr: pd.Series, egfr_cut=60.0, uacr_cut=30.0) -> pd.Series:
    """1 if eGFR<60 or UACR>=30 (any measured). 0 only if both measured and normal. Else NaN."""
    out = pd.Series(np.nan, index=egfr.index)
    positive = (egfr < egfr_cut) | (uacr >= uacr_cut)  # NaN compares False
    negative = (egfr >= egfr_cut) & (uacr < uacr_cut)
    out[negative] = 0.0
    out[positive] = 1.0
    return out


def label_cvd(df: pd.DataFrame) -> pd.Series:
    """1 if any of MCQ160B/C/D/E/F == 1; 0 if all answered 2; else NaN."""
    cols = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
    m = pd.DataFrame({c: clean_codes(df[c]) for c in cols})
    out = pd.Series(np.nan, index=df.index)
    out[(m == 2).all(axis=1)] = 0.0
    out[(m == 1).any(axis=1)] = 1.0
    return out
