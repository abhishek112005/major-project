"""Person-level stratified train/val/test split (also used for image splits in Phase 4)."""
import numpy as np
from sklearn.model_selection import train_test_split


def stratified_split(strata, seed=42, frac=(0.70, 0.15, 0.15)):
    """Return an array of 'train'/'val'/'test' per row, stratified on `strata` labels.

    Strata with fewer than 10 members are pooled into one 'rare' group so sklearn can split.
    """
    strata = np.asarray(strata).astype(str)
    vals, counts = np.unique(strata, return_counts=True)
    rare = set(vals[counts < 10])
    strata = np.array(["rare" if s in rare else s for s in strata])
    idx = np.arange(len(strata))
    tr, rest = train_test_split(idx, train_size=frac[0], stratify=strata, random_state=seed)
    va, te = train_test_split(rest, train_size=frac[1] / (frac[1] + frac[2]),
                              stratify=strata[rest], random_state=seed)
    out = np.empty(len(strata), dtype=object)
    out[tr], out[va], out[te] = "train", "val", "test"
    return out


def combined_label_strata(table, cols=("cvd", "dm", "ckd")):
    """Combined label string per person, e.g. '1_0_nan'."""
    parts = [table[c].map(lambda v: "na" if v != v else str(int(v))) for c in cols]  # NaN -> "na"
    out = parts[0]
    for p in parts[1:]:
        out = out + "_" + p
    return out.to_numpy()
