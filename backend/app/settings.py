"""Backend settings from environment variables (no hard-coded paths).

CHRONIC_RISK_MODE=real  (default) -> models/
CHRONIC_RISK_MODE=dummy           -> models_dummy/   (made by `make dummy`)
CHRONIC_RISK_MODELS_DIR overrides both.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODE = os.environ.get("CHRONIC_RISK_MODE", "real").lower()
MODELS_DIR = Path(os.environ.get("CHRONIC_RISK_MODELS_DIR", ROOT / ("models_dummy" if MODE == "dummy" else "models")))
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
MAX_IMAGE_BYTES = 10 * 1024 * 1024
