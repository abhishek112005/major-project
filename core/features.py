"""Single feature schema. The training scripts, backend validation and the UI form all use this.

Leakage rule: renal-function variables (creatinine, eGFR, UACR, urine albumin, BUN) define CKD,
so they must never appear here.
"""
import json

# Each feature: name, label, unit, min, max, default, type ("number" | "select"), options (select only)
FEATURES = [
    {"name": "age", "label": "Age", "unit": "years", "min": 18, "max": 100, "default": 50, "type": "number"},
    {"name": "sex", "label": "Sex", "unit": "", "min": 0, "max": 1, "default": 0, "type": "select",
     "options": [{"value": 0, "label": "Male"}, {"value": 1, "label": "Female"}]},
    {"name": "bmi", "label": "BMI", "unit": "kg/m2", "min": 12, "max": 70, "default": 26, "type": "number"},
    {"name": "sbp", "label": "Systolic BP", "unit": "mmHg", "min": 70, "max": 250, "default": 120, "type": "number"},
    {"name": "dbp", "label": "Diastolic BP", "unit": "mmHg", "min": 40, "max": 150, "default": 80, "type": "number"},
    {"name": "hba1c", "label": "HbA1c", "unit": "%", "min": 3.5, "max": 18, "default": 5.4, "type": "number"},
    {"name": "glucose", "label": "Fasting glucose", "unit": "mg/dL", "min": 40, "max": 600, "default": 95, "type": "number"},
    {"name": "total_chol", "label": "Total cholesterol", "unit": "mg/dL", "min": 70, "max": 500, "default": 190, "type": "number"},
    {"name": "hdl", "label": "HDL cholesterol", "unit": "mg/dL", "min": 10, "max": 150, "default": 52, "type": "number"},
    {"name": "smoking_status", "label": "Smoking", "unit": "", "min": 0, "max": 2, "default": 0, "type": "select",
     "options": [{"value": 0, "label": "Never"}, {"value": 1, "label": "Former"}, {"value": 2, "label": "Current"}]},
    {"name": "hypertension_dx", "label": "Told hypertension", "unit": "", "min": 0, "max": 1, "default": 0, "type": "select",
     "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}]},
]

FEATURE_NAMES = [f["name"] for f in FEATURES]
CATEGORICAL = [f["name"] for f in FEATURES if f["type"] == "select"]
NUMERIC = [f["name"] for f in FEATURES if f["type"] == "number"]

# Columns that define labels (or are renal-function markers): never allowed as inputs.
FORBIDDEN_INPUTS = {
    "creatinine", "scr", "egfr", "uacr", "urine_albumin", "urine_creatinine", "bun",
    "LBXSCR", "URXUMA", "URXUCR", "URDACT", "LBXSBU",
    "cvd", "dm", "ckd", "DIQ010",
    "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F",
}

# Monotone-increasing constraints per disease (section 3.7)
MONOTONE_INCREASING = {
    "cvd": ["age", "sbp"],
    "ckd": ["age", "sbp"],
    "dm": ["age", "sbp", "hba1c", "glucose", "bmi"],
}


def features_for(disease: str, dm_label_mode: str = "diagnosed_only"):
    """Feature list for a disease. Composite DM label uses HbA1c/glucose, so drop them there."""
    names = list(FEATURE_NAMES)
    if disease == "dm" and dm_label_mode == "composite":
        names = [n for n in names if n not in ("hba1c", "glucose")]
    return names


def monotone_vector(disease: str, names):
    return tuple(1 if n in MONOTONE_INCREASING[disease] else 0 for n in names)


def schema_json() -> str:
    return json.dumps(FEATURES, indent=2)
