"""FastAPI backend. Run from the project root: uvicorn backend.app.main:app --port 8000"""
import json
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.app import settings  # noqa: E402
from core import artifacts  # noqa: E402
from core.features import FEATURES  # noqa: E402
from core.notes import BANNER, SIMULATION_NOTE  # noqa: E402

FUSION_CFG = json.loads((settings.MODELS_DIR / "fusion_config.json").read_text())

app = FastAPI(title="Cardiometabolic risk prototype")
app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health():
    st = artifacts.status(settings.MODELS_DIR)
    return {"status": "ok", "dummy_artifacts": any(v != "real" for v in st.values()),
            "artifacts": st, "banner": BANNER}


@app.get("/schema")
def schema():
    return {"features": FEATURES, "risk_levels": FUSION_CFG["risk_levels"],
            "banner": BANNER, "simulation_note": SIMULATION_NOTE}