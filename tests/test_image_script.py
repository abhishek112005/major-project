"""Smoke test of training/04_aptos_image.py on a tiny fake dataset (checks plumbing only, NOT model quality)."""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_aptos_smoke_run(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "training/04_aptos_image.py"), "--smoke",
                    "--models-dir", str(tmp_path / "m"), "--results-dir", str(tmp_path / "r")], check=True)
    z = np.load(tmp_path / "m/aptos_embeddings.npz")
    assert z["embeddings"].shape == (60, 1280) and set(z["split"]) == {"train", "val", "test"}
    assert len(list((tmp_path / "r").glob("gradcam_*.png"))) == 5
    assert (tmp_path / "r/aptos_metrics_SMOKE.csv").exists()  # smoke metrics never use the real file name
