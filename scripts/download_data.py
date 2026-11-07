"""Download NHANES 2021-2023 (_L) XPT files, merge on SEQN, save data/processed/nhanes_merged.csv.

Kaggle datasets are NOT downloaded here: the commands are printed at the end (needs kaggle.json).
Usage: python scripts/download_data.py
"""
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
RAW = ROOT / cfg["paths"]["data_raw"] / "nhanes"
PROC = ROOT / cfg["paths"]["data_processed"]
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/"
FILES = ["DEMO", "BMX", "BPXO", "GHB", "GLU", "TCHOL", "HDL", "BIOPRO", "ALB_CR", "MCQ", "DIQ", "SMQ", "BPQ"]


def download(name: str) -> Path:
    dest = RAW / f"{name}_L.xpt"
    if not dest.exists():
        url = f"{BASE}{name}_L.xpt"
        print("downloading", url)
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:  # stop and let the user download by hand
            sys.exit(f"Download failed for {url}: {e}\nPlease download it manually into {RAW}")
    return dest


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    merged = None
    for name in FILES:
        df = pd.read_sas(download(name), format="xport", encoding="utf-8")
        df["SEQN"] = df["SEQN"].astype(int)
        # Some tables could hold duplicate columns already present; keep the first occurrence
        df = df[["SEQN"] + [c for c in df.columns if c != "SEQN" and (merged is None or c not in merged.columns)]]
        merged = df if merged is None else merged.merge(df, on="SEQN", how="left")
    merged.to_csv(PROC / "nhanes_merged.csv", index=False)
    print("merged shape:", merged.shape, "->", PROC / "nhanes_merged.csv")
    print("\nKaggle datasets (put kaggle.json in ~/.kaggle first):")
    print(f"  kaggle datasets download -d sulianova/cardiovascular-disease-dataset -p {ROOT/'data/raw/kaggle_cvd'} --unzip")
    print(f"  kaggle datasets download -d iammustafatz/diabetes-prediction-dataset -p {ROOT/'data/raw/kaggle_dm'} --unzip")
    print("  APTOS images: do this inside Colab (see COLAB_STEPS.md), not here.")


if __name__ == "__main__":
    main()
