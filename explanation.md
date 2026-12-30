# Project walkthrough: Cardiometabolic Risk Prototype

## What this project is

This repository is a student research prototype for estimating three health outcomes from a small set of clinical measurements:

1. **CVD** — cardiovascular disease, based on self-reported history of several heart-related conditions.
2. **DM** — diabetes, based on a reported diagnosis in the main NHANES experiment.
3. **CKD** — chronic kidney disease, based on kidney function and urine albumin markers.

It also contains a model that grades diabetic-retinopathy (DR) severity in retinal photographs. A second model combines a person's clinical information with an image representation. A web interface lets a user enter the clinical values, optionally upload a retinal photograph, and inspect the outputs.

The right way to describe the project in a presentation is: **“I built an end-to-end research prototype to compare clinical machine-learning models, retinal-image models, and graph-based multimodal fusion for three health outcomes. Because the public clinical and retinal datasets do not contain the same people, their pairing is simulated; the fusion results are an architecture experiment, not clinical evidence.”**

This is not a diagnostic or treatment tool. The repository itself prominently says it is a research prototype and not medical advice.

## At a glance: how a prediction travels

```text
11 entered clinical values
        │
        ├── validate values and apply saved training-time imputation/scaling
        │
        ├── 3 XGBoost models ──> CVD, DM, CKD raw scores (logits)
        │
        └── standardised values
                    │
          [3 XGBoost scores + 11 values] = 14-number clinical representation
                    │
Optional retinal photo ──> EfficientNet-B0 ──> 1280-number image representation
                    │
           Fusion model: project, combine, pass messages over disease graph
                    │
            calibrate scores ──> probabilities and display bands
                    │
      API response: risks, comparison, SHAP, image grade/overlay, graph effects
```

When no image is supplied, the fusion model substitutes its learned image placeholder. It still predicts from clinical input. The API processes image bytes in memory; this code does not save uploaded photos or clinical inputs to disk.

## Repository map

| Folder/file | Purpose |
|---|---|
| `core/` | Shared definitions for labels, features, preprocessing, splits, model classes, graph, pairing, metrics, and artifact notes. Training and serving import these shared definitions to reduce train/serve mismatch. |
| `training/` | Numbered data/model pipeline: NHANES clinical models, two Kaggle benchmarks, APTOS image model, synthetic pairs, fusion ablations, evaluation, and report generation. |
| `backend/app/` | FastAPI API, input checking, clinical/image/fusion prediction branches, and explanations. |
| `frontend/src/` | React interface for input forms and visualising the response. Vite serves it during development. |
| `scripts/` | NHANES download/merge, dummy-artifact creation, and artifact-ledger registration. |
| `data/raw/` | Downloaded source datasets, excluded from Git. Directories exist in this checkout, but the actual raw files are not listed here. |
| `data/processed/` | Merged/prepared data and pairing tables, excluded from Git. The local checkout contains the clinical inputs and pair files. |
| `models/` | Saved trained model weights/configuration and the artifact status ledger. Weights are excluded from Git. |
| `results/` | CSV metrics, figures, saved per-run predictions, and `REPORT.md`. |
| `tests/` | Unit and API tests for label rules, model/data helpers, and backend contracts. |
| `config.yaml` | Seeds, paths, label/split/pairing choices, model settings, and UI display thresholds. |
| `CLAUDE.md` | Project rules and amendments: reproducibility, leakage prevention, simulation caveats, and artifact bookkeeping. |
| `COLAB_STEPS.md`, `training/colab_runner.ipynb` | Instructions/notebook for running the image training stage on a Colab GPU. |
| `requirements*.txt` | Python dependencies; `frontend/package.json` records the JavaScript dependencies. |

## Data sources and what the labels mean

### NHANES: main clinical dataset

The central clinical experiment uses U.S. NHANES 2021–2023 (_L) public survey files. `scripts/download_data.py` downloads demographic, examination, lab, and questionnaire XPT files and merges them on `SEQN`, the participant identifier. It keeps one row per participant in the resulting merged table. The NHANES build step filters to adults (18+ by default), removes duplicate `SEQN` rows, and maps raw variables into the shared 11-field feature schema.

In the checked-in result files, the cohort has **8,153 adults**. Label coverage differs because the relevant questionnaire or lab values can be missing: 389 CVD labels, 277 DM labels, and 2,466 CKD labels are missing. The test set therefore has a different count for each disease.

### CVD label

`core/labels.py` checks five NHANES questionnaire fields (`MCQ160B` through `MCQ160F`, covering heart failure, coronary disease, angina, heart attack, and stroke). Any “yes” makes the label positive. The label is negative only if all five were answered “no.” Refused/don't-know codes (7 and 9) become missing; an incomplete row with no positive response is unknown rather than automatically negative.

This is a survey-history label, not a future event prediction label. The model estimates similarity to this dataset label, not the chance of a heart attack over a defined future period.

### DM label

The default in `config.yaml` is `diagnosed_only`: “yes” to `DIQ010` means positive and “no” means negative. Refused/don't-know or other response codes are treated as missing. An optional `composite` mode also calls HbA1c of at least 6.5% or fasting glucose of at least 126 mg/dL positive. Because those measurements would then define the label, `core/features.py` removes HbA1c and glucose from the DM predictors in composite mode to avoid direct leakage.

The current saved metrics correspond to the project run's configured label mode. The interface always accepts HbA1c/glucose because the served models use the features schema associated with the saved artifacts; understand that these fields are associated with the label under the composite option, which is why the feature helper has a special exclusion rule.

### CKD label

The code computes eGFR from serum creatinine using the 2021 race-free CKD-EPI equation. It uses NHANES age and sex along with serum creatinine. A participant is positive when eGFR is below 60 mL/min/1.73m² **or** urine albumin-to-creatinine ratio (UACR) is at least 30 mg/g. A negative requires both measurements and both to be normal; otherwise, if no positive marker exists, the label is missing.

The renal markers that define this label (creatinine/eGFR, UACR, urine albumin/creatinine, BUN) are explicitly forbidden as model inputs. This is a key anti-leakage design rule.

### Features supplied to the clinical models

`core/features.py` is the authoritative schema. It contains 11 fields:

| Field | Meaning / unit | Notes |
|---|---|---|
| Age | years | Adults, 18–100 accepted by API. |
| Sex | Male/Female encoded 0/1 | NHANES 1 is male, 2 female; mapped to 0/1. |
| BMI | kg/m² | Derived from measured height/weight in Kaggle CVD cleaning; NHANES BMI is used directly. |
| Systolic BP | mmHg | NHANES averages available repeated systolic readings. |
| Diastolic BP | mmHg | NHANES averages available repeated diastolic readings. |
| HbA1c | percent | Glycaemic measure. |
| Fasting glucose | mg/dL | Glycaemic measure. |
| Total cholesterol | mg/dL | Blood lipid measure. |
| HDL | mg/dL | “Good” cholesterol measurement. |
| Smoking status | Never / Former / Current = 0/1/2 | Built from NHANES ever/current questions. |
| Hypertension diagnosis | No/Yes = 0/1 | Based on the “ever told hypertension” questionnaire item. |

The browser form uses this same schema. Its valid numeric ranges, labels, select options, and defaults come from `core/features.py` through `/schema`.

### APTOS retinal images

The image task uses APTOS 2019 images and five diabetic-retinopathy grades: no DR, mild, moderate, severe, and proliferative. The image classifier predicts these grades. **A DR grade is not a diabetes diagnosis.** Training crops nearly-black margins, resizes to 224×224, applies ImageNet normalization, and uses flips/rotations/brightness augmentation on training images only.

The code's training guide describes downloading the competition images in Colab. APTOS participants and NHANES participants are not linked people. The image-to-person associations used for fusion are generated synthetically; they cannot be interpreted as genuine matched clinical observations.

### Kaggle datasets: separate benchmarks

The Kaggle cardiovascular and diabetes scripts are standalone benchmark experiments, not the models served by the app. CVD data converts age from days to years, computes BMI, removes implausible blood pressure/BMI rows, and deduplicates. Diabetes data encodes sex and smoking, removes invalid BMI, and deduplicates. In that diabetes dataset HbA1c and glucose directly define/strongly reveal the target; its very high score should not be presented as proof of general clinical prediction. The report keeps these scores separate from the NHANES/fusion experiment.

## Full training and evaluation pipeline

### 1. Download and merge data

Run `scripts/download_data.py` to fetch NHANES XPT files and create `data/processed/nhanes_merged.csv`. It prints Kaggle download commands but does not fetch Kaggle or APTOS automatically. Kaggle credentials and APTOS competition access are handled separately. The project guide asks before large downloads; APTOS downloads are large and go to Colab temporary disk.

### 2. Build labels, split people, and fit preprocessing

`training/01_nhanes_clinical.py` calls the shared NHANES functions to build features and labels. It creates a 70/15/15 train/validation/test split, stratified on the combined CVD/DM/CKD label pattern, including explicit “missing” states. The split is at participant level.

Imputation and scaling are fit using the training split only. Numeric missing values get the training median; categorical missing values get the training mode. Numeric features are standardized using training means and standard deviations. The fitted plain-dictionary preprocessor is saved and reused by the backend. XGBoost receives imputed raw values; fusion later receives the standardized values.

### 3. Train clinical XGBoost models

There is a separate XGBoost classifier for each disease. Features are selected from the schema, and monotonic constraints are configured for selected predictors (for example, age and systolic blood pressure are constrained to have non-decreasing relationships with certain outcomes). Positive class weighting addresses imbalance. Training uses early stopping against validation AUROC.

For train participants, the script also builds **out-of-fold (OOF) logits**: each labelled training participant's score comes from a model that did not train on that participant. These scores become part of the fusion model's input. Validation/test margins come from the fitted clinical model. This OOF step helps prevent fusion from learning from overly optimistic in-sample clinical scores.

The script writes the three XGBoost JSON models, feature/preprocessor artifacts, per-disease metrics, SHAP summary plots, label counts, and `nhanes_clinical_inputs.csv` (the split, labels, three clinical logits, and 11 standardized features).

### 4. Train the retinal classifier and extract image embeddings

`training/04_aptos_image.py` splits images by grade, stratified 70/15/15. It caches cropped/resized images. A weighted sampler compensates for imbalanced grade counts in the training set. EfficientNet-B0 is trained in two stages: first only its classification head is unfrozen, then the whole network is unfrozen at a lower learning rate. The checkpoint with best validation quadratic weighted kappa (QWK) is retained. QWK rewards near misses more than far-off grade errors.

After training, it reports test QWK/accuracy, saves the model and preprocessing metadata, extracts a 1,280-number pooled feature vector (embedding) for each image, and saves a few test Grad-CAM visualizations. Grad-CAM shows regions relevant to the predicted DR grade; it does not establish disease or explain the fusion model.

This stage is designed for Colab GPU use. `COLAB_STEPS.md` gives setup, data handling, outputs to bring back, and troubleshooting. There is also a `--smoke` mode using fake images for code-path checks; smoke outputs are not real model metrics.

### 5. Simulate image-person pairs

`training/05_build_pairs.py` assigns each clinical participant an image **from the same train/validation/test split**. This prevents an image assigned from the test split leaking into train, for example. Two pairing conditions are generated:

* `random`: select an image uniformly, independent of DM label.
* `dm_conditioned`: for a DM-positive participant, choose an abnormal image (grade ≥1) with probability 0.7; for a DM-negative participant choose a normal image (grade 0) with probability 0.9. If DM label is missing, selection is uniform.

These probabilities intentionally create a relationship between diabetes labels and image grades. Therefore, a DM improvement under `dm_conditioned` pairing is designed into the synthetic data relationship. It is not a biological discovery. The project writes a prominent note about this into the report, saved fusion config, API response, and UI.

### 6. Train fusion variants and graph ablations

Each person's fusion clinical input is 14 numbers: three OOF/predicted XGBoost logits plus 11 standardized features. The image input is the 1,280-number EfficientNet embedding. The model projects both inputs into a 64-dimensional space, replaces absent modalities with learned placeholders, concatenates the two vectors, and applies a shared neural layer.

The tested variants are:

| Variant | What it tests |
|---|---|
| V0a clinical only | Clinical input without image. |
| V0b image only | Image input without clinical values. |
| V1 MLP | Both modalities with an ordinary multi-output neural network; key non-graph baseline. |
| V2 GNN self | Graph network with no edges between disease nodes; self updates only. |
| V3 GNN random | Four randomly chosen directed edges; controls for edge count. |
| V4 GNN full | Every disease node sends to every other node. |
| V5 GNN pathway | Four hand-specified directed relationships: DM→CKD, DM→CVD, CKD→CVD, CVD→CKD. |

In graph variants, each of three disease nodes starts from the shared fused representation. Two message-passing layers update nodes: each node combines its own transformed state with the average transformed states of its incoming neighbours. A disease-specific readout produces its logit. The graph is a modelling prior, not proof of causality.

Training uses masked, class-weighted binary cross-entropy so a missing disease label is ignored for that disease. Positive class weights are calculated on training labels only. Modality dropout sometimes hides the clinical or image input during training so the model learns to operate with either modality absent. Early stopping selects the best validation mean AUROC. Five seeds (42–46) and two pairing modes give 70 runs.

The served checkpoints are the best validation-AUROC V5 and V1 runs under `dm_conditioned` pairing. The saved config says both used seed 43. Selection uses validation results, not test results. It also stores per-disease temperature and bias parameters fit to labelled validation outputs.

### 7. Evaluate on the held-out test set and build report

`training/07_evaluate.py` calculates per-seed test metrics from saved predictions, aggregates mean and standard deviation, creates paired AUROC bootstrap comparisons over test people (1,000 resamples), and writes calibration plots. `training/08_report.py` builds `results/REPORT.md` only from result files.

Metrics used:

* **AUROC:** how well scores rank positives above negatives across thresholds; 0.5 is random ranking. It does not tell you whether a probability is numerically trustworthy.
* **AUPRC:** precision-recall summary, useful when positives are relatively uncommon; depends on prevalence.
* **Brier score:** mean squared error of predicted probabilities; lower is better and reflects both ranking and calibration.
* **ECE:** average gap between average prediction and observed frequency across probability bins; lower is better, but depends on binning.
* **Sensitivity/specificity/F1:** threshold-based classification measures. The threshold in evaluation is selected on validation data using Youden's J (sensitivity + specificity − 1), not automatically 0.5.
* **Calibration:** temperature+bias transforms a logit `z` as `sigmoid(z/T + b)`. Both parameters are fitted on labelled validation participants. Bias is useful because class weighting shifts the raw prediction baseline. Calibration changes probabilities but does not improve the AUROC ranking.
* **Bootstrap confidence interval:** resamples test participants and reports uncertainty for a paired AUROC difference. It does not include uncertainty from choosing a different train/validation/test split, and the report does not correct for many comparisons.

## What the saved results say

`results/REPORT.md` is the central experiment summary. It reports labelled test sizes: CVD 1,164 (148 positive), DM 1,182 (162 positive), and CKD 854 (163 positive). These values match the saved predictions/report; the separate NHANES standalone metrics CSV has its own per-disease summaries.

The report's average test AUROCs across five seeds show:

| Pairing / variant | CVD | DM | CKD |
|---|---:|---:|---:|
| dm_conditioned, clinical-only V0a | 0.828 | 0.924 | 0.819 |
| dm_conditioned, MLP V1 | 0.825 | 0.955 | 0.804 |
| dm_conditioned, pathway GNN V5 | 0.823 | 0.955 | 0.798 |
| random, clinical-only V0a | 0.828 | 0.924 | 0.819 |
| random, MLP V1 | 0.824 | 0.919 | 0.805 |
| random, pathway GNN V5 | 0.820 | 0.918 | 0.792 |

The main interpretation is that the graph architecture does not show a clear advantage over the MLP in these experiments. The pathway graph does not consistently outperform the self-only, random, or fully connected graph. Adding the image has an apparent DM benefit under `dm_conditioned`, but this is exactly where the pairing rule has inserted a DM-related image association. With random pairing, the apparent effect largely disappears. The report notes that several of 36 comparisons exclude zero and no multiple-testing correction was applied.

Temperature+bias calibration improves the report's Brier and ECE values for the selected rows. Calibration does not turn these data into clinical validation. The UI's low/medium/high bands use arbitrary probability cutoffs of 0.10 and 0.30 from `config.yaml`; they are display bands, not medically selected decision thresholds.

Other result artifacts include standalone NHANES and Kaggle metric CSVs; `aptos_metrics.csv`; label counts; ablation and comparison tables; per-seed evaluations; calibration plots; SHAP plots; Grad-CAM examples; and compressed predictions for each pairing/variant/seed. The many `.npz` files are intermediate predictions used for reproducible evaluation, not raw patient input logs.

## Backend and API details

`backend/app/main.py` exposes:

| Route | Purpose |
|---|---|
| `GET /health` | Server status, dummy/real artifact ledger, required research banner. |
| `GET /schema` | The 11-field form schema, arbitrary risk-level cutoffs, banner, and simulation note. |
| `GET /demo-patients` | Five fictional example inputs. |
| `POST /predict` | Clinical JSON form field plus optional PNG/JPEG upload; returns all model/explanation outputs. |

The clinical validator rejects missing/extra fields, non-numbers, infinities, invalid select values, and out-of-range numeric values with HTTP 422 responses. Uploaded images are limited to 10 MB, PNG/JPEG, and 25 million pixels; malformed or unsupported files are rejected. Image decoding and analysis happen in memory.

On a prediction request, the service validates the clinical record; gets XGBoost margins and standardized features; optionally obtains the retinal grade, grade probabilities, embedding and Grad-CAM; runs both served fusion GNN and MLP; applies the saved calibration; calculates edge influence; and calculates top clinical SHAP contributions. It returns the research banner and the simulation note.

The GNN edge influence calculation removes one graph edge and measures the change in the target node's logit. It explains this model's sensitivity to its graph wiring for this input, not a causal effect between diseases. SHAP is restricted to the clinical XGBoost submodels. It does not explain the final fused GNN probability or the retinal network. The MLP comparison is also calibrated using calibration parameters fit for the GNN, as its note says, so it is an illustrative comparison rather than a separately calibrated competitor.

`settings.py` defaults to `models/`; `CHRONIC_RISK_MODE=dummy` selects `models_dummy/`, and `CHRONIC_RISK_MODELS_DIR` can override the path. The one-entry service cache loads models once per backend process. CORS is limited to the local Vite development origin (`http://localhost:5173`).

## Frontend details

The React app loads schema and fictional examples from the backend. It renders the banner, example buttons, schema-driven numeric/select inputs, optional retinal image picker, and Predict button. It posts a multipart request to `/predict`.

The response is rendered in four panels:

1. **Risk cards:** graph-model probabilities and arbitrary low/medium/high bands, with an MLP comparison. If an image was used, the DM card displays the simulation caveat.
2. **SHAP chart:** top clinical-model feature contributions by absolute SHAP magnitude, with sign in log-odds units.
3. **Retinal panel:** predicted DR grade and class probabilities, plus Grad-CAM overlay. It explains that the heatmap is not evidence of disease. Without an image, it says the learned image placeholder was used.
4. **Disease graph:** shows model edges and the change in target logit when each edge is removed. Thickness is relative magnitude for this person's edge effects.

The interface uses inline styles and simple components rather than a component library. `frontend/src/api.js` uses `VITE_API_URL` if set and otherwise calls the local backend at port 8000. Vite runs at port 5173.

## Reproducibility and local setup

`config.yaml` centralizes the main seed (42), five ablation seeds (42–46), path names, adult age, label thresholds, split ratios, pairing probabilities, fusion hyperparameters, image architecture/size/training stages, and display bands. The code uses these shared settings in the pipeline. Python dependencies are recorded in `requirements.txt`; the frontend uses npm.

Typical commands documented by this repository (Windows):

```powershell
# Install Python environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Start API
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000

# In another terminal, start the frontend
cd frontend
npm install
npm run dev
```

The Makefile also documents `train-tabular`, `backend`, `backend-dummy`, and `test` targets. The image stage's documented route is Colab. `scripts/make_dummy_artifacts.py` can create synthetic, meaningless weights in `models_dummy/` for UI/backend development; its guard refuses to overwrite real or unknown model artifacts. Dummy outputs must never be represented as trained model results.

## Artifact status in this checkout

`models/versions.json` currently marks all ten contract artifacts as `real` and sets `dummy: false`. The contract includes the three NHANES models, preprocessor, feature schema, image model/metadata, two fusion checkpoints, and fusion config. It records Python 3.11.9, PyTorch 2.15.0+cpu, timm 1.0.31, XGBoost 3.2.0, scikit-learn 1.9.1, and SHAP 0.51.0.

“Real” here means the artifact ledger says these are trained artifacts, not dummy placeholders. It does not mean independently audited, clinically validated, or appropriate for patient care. The weights and processed/raw datasets are excluded from source control by `.gitignore`, so sharing the Git repository alone may not reproduce the local prediction service without supplying the artifact/data files.

## Important limitations and presentation points

1. **No matched multimodal cohort:** NHANES and APTOS have different people. Synthetic image pairing cannot demonstrate that retinal images improve predictions for the clinical cohort.
2. **DM image signal is intentionally simulated:** in the primary pairing condition, image choice depends on the DM label. The large conditional DM improvement must be described as a simulation artifact.
3. **Observational survey target:** NHANES labels represent survey-reported existing disease or marker-defined CKD, not prospective risk over a fixed time horizon.
4. **Limited generalization:** model results come from particular public datasets and a particular split. The reported bootstrap intervals do not account for split variation or external validation.
5. **Multiple comparisons:** 36 paired tests are summarized without correction, so some intervals may exclude zero by chance.
6. **Probability calibration is dataset-specific:** calibration fit on one validation split may not transfer to another population. It does not guarantee an individual's predicted probability is accurate.
7. **Class imbalance and missing labels:** positive outcomes are a minority, and missing label rates vary, especially for CKD. AUROC alone does not show practical positive predictive value.
8. **Research image model:** the DR classifier is trained against APTOS grades and is not a validated eye-care tool. Grad-CAM is a visualization, not a medical explanation.
9. **Graph prior is not causality:** edges reflect chosen background assumptions and model ablation logic, not causal estimates.
10. **Arbitrary UI bands:** low/medium/high boundaries are for display only and should not be used for clinical decisions.
11. **Not medical advice:** the project is a prototype for research/education and needs appropriate external clinical validation before any real-world use.

## A simple way to explain it aloud

> “My project is a web-based prototype that estimates three health labels—heart-related disease, diabetes, and chronic kidney disease—from 11 clinical measurements. I trained separate XGBoost models for those measurements and a CNN-style EfficientNet model to grade retinal images. Then I compared a normal neural network with graph neural networks that share information between disease outputs. The clinical data and retinal images came from different public datasets, so I paired them synthetically for the experiment. The graph models did not clearly beat the ordinary neural network, and the diabetes-image improvement under one pairing setup is caused by that simulation. So this is an end-to-end modelling and software prototype, not a clinically validated prediction tool.”

## File-by-file reading guide

For a compact walkthrough of the implementation, read in this order:

1. `config.yaml` — what run settings are intended.
2. `core/features.py`, `core/labels.py`, `core/nhanes.py` — inputs and target construction.
3. `core/preprocess.py`, `core/splits.py`, `core/clinical.py` — preprocessing, data separation, and clinical models.
4. `training/01_nhanes_clinical.py` — primary tabular experiment.
5. `training/04_aptos_image.py`, then `core/models.py` image encoder section — image classifier and embeddings.
6. `core/pairing.py`, `training/05_build_pairs.py` — synthetic association, including its split safeguard.
7. `core/graph.py`, `core/models.py`, `core/fusion.py`, `training/06_fusion_train.py` — fusion architecture and ablations.
8. `core/metrics.py`, `training/07_evaluate.py`, `training/08_report.py` — scoring, uncertainty, calibration, report.
9. `backend/app/main.py`, `predict.py`, and branch modules — served prediction and explanation flow.
10. `frontend/src/App.jsx`, `Results.jsx`, and panels — user interface.
11. `results/REPORT.md` — numerical findings and caveats.

