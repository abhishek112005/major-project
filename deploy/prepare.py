"""Stage the files needed by Render and Vercel in a separate private repo."""
from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from core.artifacts import CONTRACT_FILES, status

models = root / "models"
if set(status(models).values()) != {"real"}:
    sys.exit("Check models/versions.json. Expected all real artifacts.")

out = root / "deployment-bundle"
out.mkdir(exist_ok=True)
for filename in ("Dockerfile", "requirements.txt"):
    shutil.copyfile(root / "deploy" / filename, out / filename)
modules = {
    "backend": "__init__",
    "backend/app": "__init__ clinical demo explain fusion image main predict settings",
    "core": "__init__ artifacts features graph metrics models notes preprocess",
}
for folder, names in modules.items():
    (out / folder).mkdir(parents=True, exist_ok=True)
    for name in names.split():
        source = root / folder / f"{name}.py"
        shutil.copyfile(source, out / folder / source.name)
(out / "models").mkdir(exist_ok=True)
for filename in [*CONTRACT_FILES, "versions.json"]:
    shutil.copyfile(models / filename, out / "models" / filename)

(out / "frontend" / "src").mkdir(parents=True, exist_ok=True)
for name in ("index.html", "package.json", "package-lock.json", "vite.config.js"):
    shutil.copyfile(root / "frontend" / name, out / "frontend" / name)
for source in (root / "frontend" / "src").iterdir():
    if source.suffix in {".js", ".jsx", ".css"}:
        shutil.copyfile(source, out / "frontend" / "src" / source.name)
(out / ".gitignore").write_text("node_modules/\ndist/\n__pycache__/\n.env*\n")
(out / ".dockerignore").write_text(".git\nfrontend\n**/__pycache__\n.env*\n")
print(out)
