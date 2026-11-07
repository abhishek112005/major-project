"""Artifact bookkeeping: which files in a models directory are REAL and which are still DUMMY.

versions.json holds "artifact_status": {file: "real" | "dummy"}.
"dummy" is false only when EVERY contract file is marked real. Files with no entry count as dummy.
"""
import json
import platform
from pathlib import Path

CONTRACT_FILES = [
    "nhanes_cvd.json", "nhanes_dm.json", "nhanes_ckd.json", "nhanes_preprocessor.joblib", "features.json",
    "image_model.pt", "image_meta.json", "fusion_mlp.pt", "fusion_gnn.pt", "fusion_config.json",
]  # versions.json itself is the ledger, not an artifact


def _read(models_dir: Path) -> dict:
    p = Path(models_dir) / "versions.json"
    return json.loads(p.read_text()) if p.exists() else {}


def library_versions() -> dict:
    out = {"python": platform.python_version()}
    for name, mod in (("torch", "torch"), ("timm", "timm"), ("xgboost", "xgboost"),
                      ("scikit-learn", "sklearn"), ("shap", "shap")):
        try:
            out[name] = __import__(mod).__version__
        except ImportError:
            out[name] = "not installed"
    return out


def status(models_dir) -> dict:
    """{file: 'real'|'dummy'} for every contract file (missing entries -> 'dummy')."""
    st = _read(models_dir).get("artifact_status", {})
    return {f: st.get(f, "dummy") for f in CONTRACT_FILES}


def write_status(models_dir, st: dict, extra=None):
    """Write versions.json with the status ledger and the derived `dummy` flag."""
    full = {f: st.get(f, "dummy") for f in CONTRACT_FILES}
    v = {"dummy": any(s != "real" for s in full.values()), "artifact_status": full}
    v.update(extra or library_versions())
    (Path(models_dir) / "versions.json").write_text(json.dumps(v, indent=2))
    return v


def register_real(models_dir, files):
    """Mark `files` as real (called by training scripts after they write them)."""
    st = status(models_dir)
    for f in files:
        assert f in CONTRACT_FILES, f
        st[f] = "real"
    return write_status(models_dir, st)


def has_real_artifacts(models_dir) -> bool:
    """True if the directory holds real artifacts, or contract files of unknown origin (be conservative)."""
    d = Path(models_dir)
    if any(s == "real" for s in status(d).values()):
        return True
    ledger = "artifact_status" in _read(d)  # old/absent ledger = unknown origin
    return not ledger and any((d / f).exists() for f in CONTRACT_FILES)
