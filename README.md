# Chronic disease risk prototype (CVD, diabetes, CKD)

**Research prototype. Not medical advice. Trained on unmatched public datasets with simulated image pairing.**

The project estimates the risk of cardiovascular disease (CVD), diabetes (DM) and chronic kidney disease (CKD) from clinical features and, optionally, a retinal image. It is an architecture feasibility study, not clinical evidence.

## Read this first

- **The image and patient pairs are simulated.** The clinical records (NHANES) and retinal images (APTOS 2019) come from different people.
- **The DM gain under DM-conditioned pairing is a simulation artefact.** Images were assigned with a probability that depends on the DM label. The gain is not evidence that retinal images predict diabetes in these patients.
- NHANES is cross-sectional, CVD and DM are self-reported, the CKD label comes from a single visit, survey weights were not used, and there is no external validation.

The full list is in [LIMITATIONS.md](LIMITATIONS.md).

## Method

1. Three XGBoost models (one per disease) use 11 clinical features.
2. An EfficientNet-B0, trained for diabetic retinopathy grading, turns a retinal image into a 1280-value embedding.
3. A fusion network combines both. The served model is a small graph network over the three diseases; a plain MLP is the baseline.
4. Probabilities are calibrated with temperature + bias, fitted on validation data.

Labels:

| Disease | Definition |
|---|---|
| CVD | Self-report of any of: heart failure, coronary heart disease, angina, heart attack, stroke |
| DM | Self-report of a diabetes diagnosis |
| CKD | eGFR (CKD-EPI 2021) below 60, or urine albumin-to-creatinine ratio of 30 mg/g or more |

The variables that define CKD are never used as inputs.

## Results

All values are copied from files in `results/`.

### Data (adults, NHANES 2021-2023)

| Disease | Positive | Negative | Missing label |
|---|---|---|---|
| CVD | 982 | 6782 | 389 |
| DM | 1073 | 6803 | 277 |
| CKD | 1084 | 4603 | 2466 |

### Standalone NHANES XGBoost, test split

| Disease | n | Positives | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| CVD | 1164 | 148 | 0.817 | 0.736 | 0.736 |
| DM | 1182 | 162 | 0.924 | 0.864 | 0.805 |
| CKD | 854 | 163 | 0.822 | 0.779 | 0.705 |

Thresholds were chosen on the validation split (Youden J).

### Fusion models, test AUROC (mean of 5 seeds, DM-conditioned pairing)

| Variant | CVD | DM | CKD |
|---|---|---|---|
| Clinical only (graph network) | 0.828 | 0.924 | 0.819 |
| Image only | 0.569 | 0.773 | 0.566 |
| MLP fusion | 0.825 | 0.955 | 0.804 |
| Graph network, pathway graph | 0.823 | 0.955 | 0.798 |

What these show:

- The graph network does not beat the MLP.
- The pathway graph shows no meaningful gain over the other graphs. Each random graph shares 3 of its 4 edges with the pathway graph, so that control is weak.
- Adding the image lowers CKD AUROC compared with clinical data alone.
- The DM gain appears only under DM-conditioned pairing. Under random pairing the pathway model is slightly below clinical only (0.918 against 0.924).

Full tables: [results/REPORT.md](results/REPORT.md). The pathway model against clinical only is in `results/comparisons_v5_v0a.csv`.

### Retinopathy grading (APTOS 2019, 550 test images)

Accuracy 0.751, quadratic weighted kappa 0.858. Performance is much weaker for mild, severe and proliferative disease than for no retinopathy.

### Benchmarks on Kaggle datasets (not used in the app)

| Dataset | n test | AUROC |
|---|---|---|
| Cardiovascular disease | 10291 | 0.808 |
| Diabetes prediction | 14404 | 0.979 |

## Run it (Windows)

Python 3.11. Model weights and data are not in the repository.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install fastapi uvicorn python-multipart httpx
.venv\Scripts\python -m pytest -q
```

Backend (port 8000): `make backend`. Without real model files, use `make dummy` then `make backend-dummy`.
Frontend (port 5173): `make frontend`.

## Rebuild the results

| Step | Command |
|---|---|
| Download NHANES | `.venv\Scripts\python scripts\download_data.py` |
| Clinical models | `.venv\Scripts\python training\01_nhanes_clinical.py` |
| Image model | Google Colab, see [COLAB_STEPS.md](COLAB_STEPS.md) |
| Pairing, fusion, evaluation | `training\05_build_pairs.py`, `06_fusion_train.py`, `07_evaluate.py`, `08_report.py` |
| Extra comparison | `.venv\Scripts\python scripts\compare_v5_v0a.py` |
| Figures | `.venv\Scripts\python scripts\figures\<name>.py` |

## Layout

| Folder | Contents |
|---|---|
| `core/` | Features, labels, preprocessing and models shared by training and backend |
| `training/` | Training and evaluation scripts |
| `backend/`, `frontend/` | Web app. Uploaded images and inputs are processed in memory and not stored |
| `results/` | Metrics and saved predictions |
| `figures/`, `scripts/figures/` | Paper figures, their data and scripts |
