"""FastAPI backend. Run from the project root: uvicorn backend.app.main:app --port 8000"""
import json
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.app import settings  # noqa: E402
from backend.app.clinical import InputError  # noqa: E402
from backend.app.demo import DEMO_PATIENTS  # noqa: E402
from backend.app.image import ImageError, decode_upload  # noqa: E402
from backend.app.predict import Service  # noqa: E402
from core import artifacts  # noqa: E402
from core.features import FEATURES  # noqa: E402
from core.notes import BANNER, SIMULATION_NOTE  # noqa: E402

FUSION_CFG = json.loads((settings.MODELS_DIR / "fusion_config.json").read_text())

app = FastAPI(title="Cardiometabolic risk prototype")
app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@lru_cache(maxsize=1)
def service():
    return Service()


@app.get("/health")
def health():
    st = artifacts.status(settings.MODELS_DIR)
    return {"status": "ok", "dummy_artifacts": any(v != "real" for v in st.values()),
            "artifacts": st, "banner": BANNER}


@app.get("/schema")
def schema():
    return {"features": FEATURES, "risk_levels": FUSION_CFG["risk_levels"],
            "banner": BANNER, "simulation_note": SIMULATION_NOTE}


@app.get("/demo-patients")
def demo_patients():
    return {"note": "Fictional example inputs, not real people.", "patients": DEMO_PATIENTS}


@app.post("/predict")
def predict(clinical: str = Form(...), image: UploadFile | None = File(None)):
    try:
        inputs = json.loads(clinical)
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail=["clinical: not valid JSON"]) from None
    if not isinstance(inputs, dict):
        raise HTTPException(status_code=422, detail=["clinical: must be a JSON object"])
    try:
        pil = None
        if image is not None and image.filename:
            pil = decode_upload(image.file.read(settings.MAX_IMAGE_BYTES + 1))
        return service().predict(inputs, pil)
    except InputError as e:
        raise HTTPException(status_code=422, detail=e.errors) from None
    except ImageError as e:
        raise HTTPException(status_code=422, detail=[f"image: {e}"]) from None