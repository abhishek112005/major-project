"""Mark files in models/ as real after checking they exist. Usage: python scripts/register_artifacts.py image_model.pt image_meta.json
Run `python scripts/register_artifacts.py` with no names to print the current status."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.artifacts import register_real, status  # noqa: E402

models = ROOT / "models"
names = sys.argv[1:]
for n in names:
    if not (models / n).exists():
        sys.exit(f"{n} not found in {models}")
if names:
    register_real(models, names)
for f, s in status(models).items():
    print(f"{s:6s} {f}")
