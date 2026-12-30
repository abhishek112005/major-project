"""Test predictions of the standalone NHANES XGBoost models (used by fig10 and fig11).

The margins come from the saved models. Calibration (temperature + bias) and the
Youden threshold are fitted on the validation split with core/metrics.py, exactly
as in training/01_nhanes_clinical.py, and must equal results/nhanes_metrics.csv.
"""
import sys

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from _style import RESULTS, ROOT

sys.path.insert(0, str(ROOT))
from core import features as F  # noqa: E402
from core.metrics import (calibration_variants, classification_metrics,  # noqa: E402
                          youden_threshold)
from core.nhanes import build_table  # noqa: E402
from core.preprocess import TabularPreprocessor  # noqa: E402

DISEASES = ["cvd", "dm", "ckd"]


def load_split():
    """Raw feature table with the split recorded at training time."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    processed = ROOT / cfg["paths"]["data_processed"]
    raw = pd.read_csv(processed / "nhanes_merged.csv")
    mode = cfg["labels"]["dm_label_mode"]
    table = build_table(raw, cfg["labels"]["adult_min_age"], mode)
    split = pd.read_csv(processed / "nhanes_clinical_inputs.csv")[["SEQN", "split"]]
    return table.merge(split, on="SEQN", validate="one_to_one"), mode


def test_predictions():
    """{disease: dict with test labels, calibrated probabilities, threshold and AUROC}."""
    table, mode = load_split()
    pre = TabularPreprocessor.from_dict(
        joblib.load(ROOT / "models" / "nhanes_preprocessor.joblib"))
    imputed = pre.impute_raw(table)
    saved = pd.read_csv(RESULTS / "nhanes_metrics.csv")
    saved = saved[saved.calibration == "temperature_bias"].set_index("disease")

    out = {}
    for disease in DISEASES:
        model = XGBClassifier()
        model.load_model(ROOT / "models" / f"nhanes_{disease}.json")
        cols = [pre.columns.index(n) for n in F.features_for(disease, mode)]
        margin = model.predict(imputed[:, cols], output_margin=True)

        y = table[disease].to_numpy()
        val = (table.split == "val").to_numpy() & ~np.isnan(y)
        test = (table.split == "test").to_numpy() & ~np.isnan(y)
        fns, _ = calibration_variants(y[val].astype(int), margin[val])
        calibrate = fns["temperature_bias"]
        threshold = youden_threshold(y[val].astype(int), calibrate(margin[val]))
        labels, probs = y[test].astype(int), calibrate(margin[test])

        result = classification_metrics(labels, probs, threshold)
        result.update(y=labels, p=probs, auroc=roc_auc_score(labels, probs))
        row = saved.loc[disease]
        for key in ("auroc", "sensitivity", "specificity", "threshold"):
            assert abs(result[key] - row[key]) < 1e-4, (disease, key, result[key], row[key])
        assert len(labels) == row.n_test and labels.sum() == row.n_test_pos, disease
        out[disease] = result
    print("check passed: predictions reproduce results/nhanes_metrics.csv")
    return out
