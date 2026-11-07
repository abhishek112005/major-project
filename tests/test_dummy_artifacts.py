"""Dummy generator: complete output in its own dir, correct ledger, and it must never touch real artifacts."""
import json
import subprocess
import sys
from pathlib import Path

from core import artifacts

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = str(ROOT / "scripts" / "make_dummy_artifacts.py")


def test_dummy_artifacts_complete_and_flagged(tmp_path):
    subprocess.run([sys.executable, SCRIPT, "--out", str(tmp_path)], check=True)
    for f in artifacts.CONTRACT_FILES + ["versions.json"]:
        assert (tmp_path / f).exists(), f
    v = json.loads((tmp_path / "versions.json").read_text())
    assert v["dummy"] is True and set(v["artifact_status"].values()) == {"dummy"}


def test_dummy_refuses_real_dir(tmp_path):
    (tmp_path / "nhanes_cvd.json").write_text("{}")
    artifacts.register_real(tmp_path, ["nhanes_cvd.json"])
    r = subprocess.run([sys.executable, SCRIPT, "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode != 0 and "REFUSING" in r.stderr + r.stdout
    assert (tmp_path / "nhanes_cvd.json").read_text() == "{}"  # untouched


def test_dummy_refuses_unlabelled_existing_files(tmp_path):
    (tmp_path / "features.json").write_text("[]")  # no versions.json -> unknown origin -> protected
    assert subprocess.run([sys.executable, SCRIPT, "--out", str(tmp_path)]).returncode != 0


def test_dummy_flag_false_only_when_all_real(tmp_path):
    for f in artifacts.CONTRACT_FILES[:-1]:
        artifacts.register_real(tmp_path, [f])
        assert artifacts.write_status(tmp_path, artifacts.status(tmp_path))["dummy"] is True
    v = artifacts.register_real(tmp_path, [artifacts.CONTRACT_FILES[-1]])
    assert v["dummy"] is False
