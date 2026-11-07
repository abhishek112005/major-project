"""`make dummy` must produce every file in the artifact contract (BUILD_PLAN section 4)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["nhanes_cvd.json", "nhanes_dm.json", "nhanes_ckd.json", "nhanes_preprocessor.joblib",
            "features.json", "image_model.pt", "image_meta.json", "fusion_mlp.pt", "fusion_gnn.pt",
            "fusion_config.json", "versions.json"]


def test_dummy_artifacts_complete():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_dummy_artifacts.py")], check=True)
    for f in REQUIRED:
        assert (ROOT / "models" / f).exists(), f
    assert json.loads((ROOT / "models" / "versions.json").read_text())["dummy"] is True
