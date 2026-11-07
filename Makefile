# On Windows use Git Bash or `make` via choco; or run the commands directly.
PY ?= .venv/Scripts/python

setup:
	python -m venv .venv
	$(PY) -m pip install -r requirements.txt

dummy:
	$(PY) scripts/make_dummy_artifacts.py

train-tabular:
	$(PY) scripts/download_data.py
	$(PY) training/01_nhanes_clinical.py
	$(PY) training/02_kaggle_cvd.py
	$(PY) training/03_kaggle_diabetes.py

backend:
	$(PY) -m uvicorn backend.app.main:app --reload --port 8000

frontend:
	cd frontend && npm install && npm run dev

test:
	$(PY) -m pytest -q
