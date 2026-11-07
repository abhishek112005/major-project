import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app.main import app  # noqa: E402
from core.notes import BANNER  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["dummy_artifacts"] is False and j["banner"] == BANNER


def test_schema_matches_saved_features_json():
    j = client.get("/schema").json()
    saved = json.loads((ROOT / "models" / "features.json").read_text())
    assert j["features"] == saved and len(saved) == 11
    assert j["risk_levels"]["low_max"] == 0.10 and j["banner"] == BANNER


def test_cors_only_for_vite_origin():
    ok = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers