"""Benchmark: Kaggle Cardiovascular Disease dataset (70,000 rows). NOT used in the app.

Needs data/raw/kaggle_cvd/cardio_train.csv (semicolon-separated). See scripts/download_data.py for the command.
Output: results/kaggle_cvd_metrics.csv, results/shap_kaggle_cvd.png
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.kaggle import clean_cvd, run_benchmark  # noqa: E402

csv = ROOT / "data/raw/kaggle_cvd/cardio_train.csv"
if not csv.exists():
    sys.exit(f"Missing {csv}. Download it first (see scripts/download_data.py for the kaggle command).")

raw = pd.read_csv(csv, sep=";")
df = clean_cvd(raw)
print(f"rows: raw={len(raw)} cleaned={len(df)}  positive rate={df['cardio'].mean():.3f}")
res = run_benchmark(df, "cardio", increasing=["age", "ap_hi", "bmi"], name="kaggle_cvd",
                    results_dir=str(ROOT / "results"))
print(res[["calibration", "auroc", "auprc", "brier", "ece"]].to_string(index=False))
