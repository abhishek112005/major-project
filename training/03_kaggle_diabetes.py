"""Benchmark: Kaggle Diabetes Prediction dataset (100,000 rows, ~8.5% positive). NOT used in the app.

Needs data/raw/kaggle_dm/diabetes_prediction_dataset.csv. HbA1c and glucose DEFINE diabetes, so a very high
AUROC here is expected and says little about clinical usefulness. Reported as a benchmark only.
Output: results/kaggle_dm_metrics.csv, results/shap_kaggle_dm.png
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.kaggle import clean_dm, run_benchmark  # noqa: E402

csv = ROOT / "data/raw/kaggle_dm/diabetes_prediction_dataset.csv"
if not csv.exists():
    sys.exit(f"Missing {csv}. Download it first (see scripts/download_data.py for the kaggle command).")

raw = pd.read_csv(csv)
df = clean_dm(raw)
print(f"rows: raw={len(raw)} cleaned={len(df)}  positive rate={df['diabetes'].mean():.3f}")
res = run_benchmark(df, "diabetes", increasing=["age", "bmi", "HbA1c_level", "blood_glucose_level"],
                    name="kaggle_dm", results_dir=str(ROOT / "results"))
print(res[["calibration", "auroc", "auprc", "brier", "ece"]].to_string(index=False))
