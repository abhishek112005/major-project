import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.fusion import FusionBranch  # noqa: E402
from core import fusion as FU  # noqa: E402


@pytest.fixture(scope="module")
def branch():
    return FusionBranch()


@pytest.fixture(scope="module")
def test_split():
    emb = np.load(ROOT / "models/aptos_embeddings.npz")["embeddings"]
    data = FU.load_data(ROOT / "data/processed/nhanes_clinical_inputs.csv",
                        ROOT / "data/processed/pairs_dm_conditioned.csv", emb)
    return data["test"]["x_c"].numpy(), data["test"]["x_r"].numpy()


def _saved(branch, variant):
    seed = branch.cfg["served_seeds"][variant]
    return np.load(ROOT / f"results/preds/dm_conditioned__{variant}__seed{seed}.npz")["test_logits"]


def test_gnn_matches_saved_test_logits(branch, test_split):
    got = branch.predict(*test_split)["gnn"]["logits"]
    assert np.allclose(got, _saved(branch, "V5_gnn_pathway"), atol=1e-4)


def test_mlp_matches_saved_test_logits(branch, test_split):
    got = branch.predict(*test_split)["mlp"]["logits"]
    assert np.allclose(got, _saved(branch, "V1_mlp"), atol=1e-4)


def test_no_image_path_runs_and_differs(branch, test_split):
    x_c, x_r = test_split
    a = branch.predict(x_c[:50])["gnn"]["logits"]
    b = branch.predict(x_c[:50], x_r[:50])["gnn"]["logits"]
    assert a.shape == (50, 3) and np.isfinite(a).all() and not np.allclose(a, b)


def test_probabilities_and_levels(branch, test_split):
    out = branch.predict(test_split[0][:100])["gnn"]
    assert ((out["prob"] > 0) & (out["prob"] < 1)).all()
    assert {l for row in out["level"] for l in row} <= {"low", "medium", "high"}


def test_level_boundaries(branch):
    lv = branch.cfg["risk_levels"]
    assert branch.level(lv["low_max"]) == "low"
    assert branch.level(lv["low_max"] + 1e-6) == "medium"
    assert branch.level(lv["medium_max"]) == "medium"
    assert branch.level(lv["medium_max"] + 1e-6) == "high"