import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.clinical import ClinicalBranch  # noqa: E402
from backend.app.explain import ShapExplainer  # noqa: E402
from core.features import FEATURES, FEATURE_NAMES  # noqa: E402

branch = ClinicalBranch()
expl = ShapExplainer(branch)
row = pd.DataFrame([{f["name"]: f["default"] for f in FEATURES}])


def test_top_features_shape():
    out = expl.top_features(row, k=5)
    assert set(out) == {"cvd", "dm", "ckd"}
    for items in out.values():
        assert len(items) == 5
        assert all(i["feature"] in FEATURE_NAMES for i in items)
        mags = [abs(i["shap"]) for i in items]
        assert mags == sorted(mags, reverse=True)


def test_shap_adds_up_to_margin():
    X = branch.pre.impute_raw(row)
    for d, e in expl.expl.items():
        cols = branch.cols[d]
        names = [FEATURE_NAMES[c] for c in cols]
        sv = np.asarray(e.shap_values(pd.DataFrame(X[:, cols], columns=names)))[0]
        margin = branch.margins(row)[0, ["cvd", "dm", "ckd"].index(d)]
        assert abs(sv.sum() + float(np.ravel(e.expected_value)[0]) - margin) < 1e-3