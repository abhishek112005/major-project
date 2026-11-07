import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import settings  # noqa: E402
from backend.app.clinical import ClinicalBranch, validate  # noqa: E402
from backend.app.demo import DEMO_PATIENTS  # noqa: E402
from backend.app.fusion import FusionBranch  # noqa: E402
from backend.app.main import app  # noqa: E402
from core.features import FEATURE_NAMES  # noqa: E402
from core.notes import BANNER, SIMULATION_NOTE  # noqa: E402

client = TestClient(app)
DIS = ["cvd", "dm", "ckd"]


def _post(inputs, image_bytes=None, raw=None):
    data = {"clinical": raw if raw is not None else json.dumps(inputs)}
    files = {"image": ("x.png", image_bytes, "image/png")} if image_bytes is not None else None
    return client.post("/predict", data=data, files=files)


def _png():
    yy, xx = np.mgrid[:300, :300]
    a = np.zeros((300, 300, 3), np.uint8)
    a[(yy - 150) ** 2 + (xx - 150) ** 2 < 120 ** 2] = (180, 90, 60)
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return b.getvalue()


def test_demo_patients_valid():
    j = client.get("/demo-patients").json()
    assert len(j["patients"]) == 5
    for p in j["patients"]:
        assert list(validate(p["inputs"])) == FEATURE_NAMES


def test_predict_without_image_for_all_demo_patients():
    for p in DEMO_PATIENTS:
        r = _post(p["inputs"])
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["banner"] == BANNER and j["simulation_note"] == SIMULATION_NOTE
        assert j["modalities_used"] == {"clinical": True, "image": False, "image_placeholder_used": True}
        assert j["image"] is None
        for d in DIS:
            assert 0 < j["risks"][d]["probability"] < 1
            assert j["risks"][d]["level"] in {"low", "medium", "high"}
        assert {e["edge"] for e in j["edge_influences"]["edges"]} == set(FusionBranch().cfg["edges"])
        assert all(np.isfinite(e["delta_logit"]) for e in j["edge_influences"]["edges"])
        assert set(j["shap"]["top_features"]) == set(DIS)


def test_matches_direct_computation():
    inputs = DEMO_PATIENTS[2]["inputs"]
    df = pd.DataFrame([validate(inputs)], columns=FEATURE_NAMES)
    x, _ = ClinicalBranch().fusion_input(df)
    direct = FusionBranch().predict(x)["gnn"]["prob"][0]
    j = _post(inputs).json()
    assert np.allclose([j["risks"][d]["probability"] for d in DIS], direct, atol=1e-6)


def test_predict_with_image():
    inputs = DEMO_PATIENTS[2]["inputs"]
    no_img = _post(inputs).json()
    r = _post(inputs, _png())
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["modalities_used"]["image"] is True and j["modalities_used"]["image_placeholder_used"] is False
    assert j["image"]["grade_name"] and "not a diabetes diagnosis" in j["image"]["note"]
    assert j["image"]["gradcam_png_base64"] and "embedding" not in j["image"]
    assert j["risks"]["dm"]["simulation_note"] == SIMULATION_NOTE
    assert [j["risks"][d]["probability"] for d in DIS] != [no_img["risks"][d]["probability"] for d in DIS]


def test_bad_clinical_inputs_rejected():
    good = DEMO_PATIENTS[0]["inputs"]
    bad_cases = [{**good, "age": 5}, {**good, "sex": 2}, {**good, "creatinine": 1.0},
                 {k: v for k, v in good.items() if k != "hdl"}, {**good, "sbp": "abc"}]
    for b in bad_cases:
        r = _post(b)
        assert r.status_code == 422 and isinstance(r.json()["detail"], list)


def test_bad_json_rejected():
    assert _post(None, raw="{not json").status_code == 422
    assert _post(None, raw="[1, 2]").status_code == 422


def test_bad_images_rejected():
    good = DEMO_PATIENTS[0]["inputs"]
    assert _post(good, b"not an image").status_code == 422
    assert _post(good, b"0" * (settings.MAX_IMAGE_BYTES + 1)).status_code == 422