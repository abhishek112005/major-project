"""Clinical branch: input validation, preprocessing, 3 XGBoost margins, 14-d fusion input."""
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb

from backend.app import settings
from core.features import FEATURES, FEATURE_NAMES, features_for
from core.preprocess import TabularPreprocessor

DISEASES = ["cvd", "dm", "ckd"]  # same order as graph NODES


class InputError(ValueError):
    """Raised with a list of readable problems (the API turns it into a 422)."""

    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


def validate(inputs: dict) -> dict:
    """Check all 11 fields against FEATURES. Returns floats in schema order."""
    errors, out = [], {}
    for name in sorted(set(inputs) - set(FEATURE_NAMES)):
        errors.append(f"{name}: not an accepted field")
    for f in FEATURES:
        n = f["name"]
        if n not in inputs or inputs[n] is None:
            errors.append(f"{n}: missing")
            continue
        try:
            v = float(inputs[n])
        except (TypeError, ValueError):
            errors.append(f"{n}: must be a number")
            continue
        if not np.isfinite(v):
            errors.append(f"{n}: must be a finite number")
        elif f["type"] == "select":
            if v not in {float(o["value"]) for o in f["options"]}:
                errors.append(f"{n}: must be one of {[o['value'] for o in f['options']]}")
        elif not (f["min"] <= v <= f["max"]):
            errors.append(f"{n}: must be between {f['min']} and {f['max']} {f['unit']}".strip())
        out[n] = v
    if errors:
        raise InputError(errors)
    return out


class ClinicalBranch:
    def __init__(self, models_dir=None):
        d = Path(models_dir or settings.MODELS_DIR)
        self.pre = TabularPreprocessor.from_dict(joblib.load(d / "nhanes_preprocessor.joblib"))
        self.models, self.cols = {}, {}
        for dis in DISEASES:
            m = xgb.XGBClassifier()
            m.load_model(d / f"nhanes_{dis}.json")
            self.models[dis] = m
            self.cols[dis] = [self.pre.columns.index(n) for n in features_for(dis)]

    def margins(self, df):
        """(n, 3) raw XGBoost margins [cvd, dm, ckd] from a DataFrame with the 11 feature columns."""
        X = self.pre.impute_raw(df)
        return np.column_stack([self.models[d].predict(X[:, self.cols[d]], output_margin=True)
                                for d in DISEASES])

    def fusion_input(self, df):
        """(n, 14) = 3 margins + 11 standardised features, plus the margins alone."""
        marg = self.margins(df)
        z = self.pre.transform(df)
        return np.hstack([marg, z]).astype(np.float32), marg