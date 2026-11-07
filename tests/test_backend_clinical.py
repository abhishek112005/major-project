import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.clinical import ClinicalBranch, InputError, validate  # noqa: E402
from core.features import FEATURES, FEATURE_NAMES  # noqa: E402
from core.nhanes import build_table  # noqa: E402


@pytest.fixture(scope="module")
def sample():
    raw = pd.read_csv(ROOT / "data/processed/nhanes_merged.csv")
    table = build_table(raw, 18, "diagnosed_only")
    saved = pd.read_csv(ROOT / "data/processed/nhanes_clinical_inputs.csv")
    m = table[["SEQN"] + FEATURE_NAMES].merge(saved, on="SEQN")
    assert len(m) == len(saved)
    m = m[m["split"].isin(["val", "test"])]  # train logits are out-of-fold, so skip them
    return m.sample(300, random_state=0)


@pytest.fixture(scope="module")
def branch():
    return ClinicalBranch()


def test_margins_match_training(branch, sample):
    got = branch.margins(sample[FEATURE_NAMES])
    want = sample[["logit_cvd", "logit_dm", "logit_ckd"]].to_numpy()
    assert np.allclose(got, want, atol=1e-4), np.abs(got - want).max()


def test_standardised_features_match_training(branch, sample):
    got = branch.pre.transform(sample[FEATURE_NAMES])
    want = sample[[f"z_{n}" for n in FEATURE_NAMES]].to_numpy()
    assert np.allclose(got, want, atol=1e-5), np.abs(got - want).max()


def test_fusion_input_shape(branch, sample):
    x, marg = branch.fusion_input(sample[FEATURE_NAMES])
    assert x.shape == (300, 14) and marg.shape == (300, 3)


def test_validate_accepts_defaults():
    out = validate({f["name"]: f["default"] for f in FEATURES})
    assert list(out) == FEATURE_NAMES


def test_validate_rejects_bad_input():
    good = {f["name"]: f["default"] for f in FEATURES}
    for bad in ({**good, "age": 5}, {**good, "sex": 2}, {**good, "creatinine": 1.0},
                {k: v for k, v in good.items() if k != "hdl"}, {**good, "sbp": "abc"}):
        with pytest.raises(InputError):
            validate(bad)