"""Five fictional demo patients (illustrative inputs only, not real people)."""

DEMO_PATIENTS = [
    {"id": "young_healthy", "name": "Younger adult, healthy values",
     "inputs": {"age": 28, "sex": 0, "bmi": 22.5, "sbp": 112, "dbp": 70, "hba1c": 5.1, "glucose": 88,
                "total_chol": 170, "hdl": 60, "smoking_status": 0, "hypertension_dx": 0}},
    {"id": "borderline", "name": "Middle-aged, borderline glucose",
     "inputs": {"age": 52, "sex": 1, "bmi": 29, "sbp": 128, "dbp": 82, "hba1c": 5.9, "glucose": 108,
                "total_chol": 205, "hdl": 48, "smoking_status": 1, "hypertension_dx": 0}},
    {"id": "diabetes_pattern", "name": "High HbA1c and glucose",
     "inputs": {"age": 58, "sex": 0, "bmi": 33, "sbp": 138, "dbp": 86, "hba1c": 8.4, "glucose": 165,
                "total_chol": 215, "hdl": 38, "smoking_status": 1, "hypertension_dx": 1}},
    {"id": "older_hypertensive", "name": "Older adult with hypertension",
     "inputs": {"age": 72, "sex": 1, "bmi": 27, "sbp": 156, "dbp": 88, "hba1c": 5.8, "glucose": 104,
                "total_chol": 190, "hdl": 50, "smoking_status": 0, "hypertension_dx": 1}},
    {"id": "multi_risk", "name": "Several risk factors together",
     "inputs": {"age": 68, "sex": 0, "bmi": 35, "sbp": 152, "dbp": 90, "hba1c": 9.1, "glucose": 190,
                "total_chol": 230, "hdl": 36, "smoking_status": 2, "hypertension_dx": 1}},
]