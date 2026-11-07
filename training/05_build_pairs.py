"""Build the simulated NHANES<->APTOS pairs for both pairing modes (seed 42).

Needs: data/processed/nhanes_clinical_inputs.csv (from 01) and models/aptos_embeddings.npz (from Colab).
Output: data/processed/pairs_dm_conditioned.csv, pairs_random.csv  (SEQN, split, image_idx, grade)
Prints how often each DM group gets an abnormal image, so the artifact is visible.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.pairing import build_pairs  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
PROC, MODELS = ROOT / cfg["paths"]["data_processed"], ROOT / cfg["paths"]["models"]


def main():
    people = pd.read_csv(PROC / "nhanes_clinical_inputs.csv")
    z = np.load(MODELS / "aptos_embeddings.npz")
    grades, img_split = z["grades"], z["split"]
    pc = cfg["pairing"]
    for mode in pc["modes"]:
        idx = build_pairs(people["split"], people["dm"], img_split, grades, mode, cfg["seed"],
                          p_pos_abnormal=pc["dm_pos_abnormal_prob"], p_neg_normal=pc["dm_neg_normal_prob"])
        out = pd.DataFrame({"SEQN": people["SEQN"], "split": people["split"], "image_idx": idx, "grade": grades[idx]})
        assert (img_split[idx] == people["split"].to_numpy()).all(), "pair crossed a split!"
        out.to_csv(PROC / f"pairs_{mode}.csv", index=False)
        ab = (out["grade"] >= 1).groupby(people["dm"].fillna(-1)).mean().round(3).to_dict()
        print(f"{mode}: P(abnormal image | DM) = {ab}  (-1 = DM label missing)")


if __name__ == "__main__":
    main()
