"""Paired bootstrap CI for the test AUROC difference V5 (pathway GNN) minus V0a.

Both are the same GNN; V0a has the image input switched off, so this is the
like-for-like estimate of what adding the image changes.

Uses the saved predictions in results/preds and the same method as
training/07_evaluate.py (1000 resamples of test people, AUROC difference
averaged over 5 seeds, same random resamples). Nothing is retrained.

Output: results/comparisons_v5_v0a.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The module name starts with a digit, so it cannot be imported the normal way.
spec = importlib.util.spec_from_file_location("evaluate", ROOT / "training" / "07_evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)

NEW_PAIR = ("V5_gnn_pathway", "V0a_clinical_only")
CHECK_PAIR = ("V1_mlp", "V0a_clinical_only")  # already published, used as a check


def main():
    runs = evaluate.load_all()

    # comparisons() draws its resamples in a fixed order, so adding pairs does
    # not change them.
    evaluate.PAIRS = [CHECK_PAIR, NEW_PAIR]
    table = evaluate.comparisons(runs)

    saved = pd.read_csv(evaluate.RESULTS / "comparisons.csv")
    keys = ["pairing", "disease", "A", "B"]
    values = ["auroc_diff_A_minus_B", "ci_low", "ci_high"]
    check = table.merge(saved, on=keys, suffixes=("_new", "_saved"))
    assert len(check) == 6, "expected the 6 published V1 minus V0a rows"
    for column in values:
        assert np.allclose(check[f"{column}_new"], check[f"{column}_saved"]), column
    print("check passed: V1 minus V0a matches comparisons.csv")

    new = table[table["A"] == NEW_PAIR[0]]
    new.to_csv(evaluate.RESULTS / "comparisons_v5_v0a.csv", index=False)
    print(new.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))


if __name__ == "__main__":
    main()
