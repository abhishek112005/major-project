# CLAUDE.md: Chronic-risk prototype (CVD / DM / CKD)

The full spec is in BUILD_PLAN.md. Work phase by phase and STOP where the plan says STOP.

## Ground rules
1. **Never fabricate results.** Every metric in the README, plots, or UI must come from a file in `results/`. If a number does not exist yet, write "pending".
2. **Report honestly.** If the GNN does not beat the MLP, or the pathway graph does not beat the random graph, say so plainly. Do not tune until it wins.
3. **No train/serve skew.** Feature definitions, preprocessing, label logic, eGFR, model classes and image preprocessing live once in `core/`. Training scripts and the backend both import from it.
4. **No leakage.** Label-defining variables are never inputs for that label. Fit all preprocessing on the training split only. Image pairs never cross splits.
5. **Reproducible.** Fixed seeds (default 42), pinned dependencies, config in `config.yaml`, no hard-coded paths.
6. **Beginner-friendly.** Comment the code, keep functions short, explain choices in docstrings. Simple over clever. The owner is a student and will present this.
7. **Ask before big downloads** (>1 GB) and before spending money or compute. Never commit data or model weights.
8. **Privacy.** The backend never stores uploaded images or patient inputs. Process in memory only. Do not log request bodies.
9. Every user-facing screen carries the banner: *"Research prototype. Not medical advice. Trained on unmatched public datasets with simulated image pairing."*

## Run commands (Windows: use the venv Python)
- Setup: `python -m venv .venv` then `.venv\Scripts\python -m pip install -r requirements.txt`
- Tests: `.venv\Scripts\python -m pytest -q` (or `make test`)
- Dummy artifacts: `make dummy`
- Backend: `make backend` (uvicorn, port 8000)
- Frontend: `make frontend` (Vite, port 5173)
- Image model training runs in Colab only (see COLAB_STEPS.md).

## Design amendments (decided with the owner; override BUILD_PLAN.md where they differ)
- **Calibration (was 3.9, one scalar T per disease):** now temperature + bias (Platt-style),
  `p = sigmoid(z / T_k + b_k)`, fit by L-BFGS on **labelled validation samples only**. Class weights are kept
  (they shift probabilities upward; temperature alone cannot undo that). Results report three rows per disease:
  `uncalibrated`, `temperature`, `temperature_bias`. `fusion_config.json` holds `temperatures` and `biases`
  (the backend uses the temperature+bias variant). Code: `core/metrics.py` (`evaluate_variants`).
- **Artifact ledger:** `models/versions.json` has `artifact_status` (real|dummy per contract file); `dummy` is false only
  when every file is real. Dummy artifacts live in `models_dummy/` (`make dummy`, `make backend-dummy`); the generator
  refuses to write into a directory containing real or unlabelled artifacts. `scripts/register_artifacts.py` prints/updates the ledger.
- **Served fusion checkpoints** (`fusion_gnn.pt`, `fusion_mlp.pt`) come from the primary `dm_conditioned` pairing, best seed by
  VALIDATION mean AUROC. Image benefit for DM under that pairing is a simulation artifact.
- **Simulation note (decided):** the served model uses `dm_conditioned` pairing, so retinal influence on DM risk is a
  simulation artifact. `core/notes.py` holds `SIMULATION_NOTE`/`BANNER`; `fusion_config.json` carries both. The backend must
  return the note in `/predict` and `/health`; the UI must show it beside the DM risk card and next to the retina panel when an
  image is used; README and LIMITATIONS must state it; REPORT.md states it with numbers.
