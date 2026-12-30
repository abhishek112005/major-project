"""SHAP feature importance of the three NHANES clinical XGBoost models.

Input : models/nhanes_{cvd,dm,ckd}.json, models/nhanes_preprocessor.joblib,
        data/processed/nhanes_merged.csv and nhanes_clinical_inputs.csv
Output: figures/fig06_shap.png and figures/data/fig06_shap.csv

SHAP values are computed from the saved models for the test-split participants,
the same sample that training/01_nhanes_clinical.py used. Nothing is retrained.
Importance is the mean absolute SHAP value, in log-odds.
"""
import sys

import joblib
import numpy as np
import pandas as pd
import shap
import yaml
from xgboost import XGBClassifier

from _style import DATA, DOUBLE_COLUMN, ROOT, apply_style, plt, save

sys.path.insert(0, str(ROOT))
from core import features as F  # noqa: E402
from core.nhanes import build_table  # noqa: E402
from core.preprocess import TabularPreprocessor  # noqa: E402

NAME = "fig06_shap"
DISEASES = ["cvd", "dm", "ckd"]
BAR_COLOR = "#1F77B4"


def load_test_people():
    """Raw feature table of the test split, with the logits saved at training."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    processed = ROOT / cfg["paths"]["data_processed"]
    raw = pd.read_csv(processed / "nhanes_merged.csv")
    table = build_table(raw, cfg["labels"]["adult_min_age"], cfg["labels"]["dm_label_mode"])
    saved = pd.read_csv(processed / "nhanes_clinical_inputs.csv")
    saved = saved[["SEQN", "split", "logit_cvd", "logit_dm", "logit_ckd"]]
    merged = table.merge(saved, on="SEQN", validate="one_to_one")
    return merged[merged.split == "test"], cfg["labels"]["dm_label_mode"]


def importance():
    people, dm_mode = load_test_people()
    pre = TabularPreprocessor.from_dict(
        joblib.load(ROOT / "models" / "nhanes_preprocessor.joblib"))
    imputed = pre.impute_raw(people)

    rows = []
    for disease in DISEASES:
        model = XGBClassifier()
        model.load_model(ROOT / "models" / f"nhanes_{disease}.json")
        names = F.features_for(disease, dm_mode)
        x = pd.DataFrame(imputed[:, [pre.columns.index(n) for n in names]], columns=names)
        # The saved model must give the same outputs as it did at training time.
        margin = model.predict(x.to_numpy(), output_margin=True)
        assert np.abs(margin - people[f"logit_{disease}"]).max() < 1e-4, disease

        values = shap.TreeExplainer(model).shap_values(x)
        for name, value in zip(names, np.abs(values).mean(axis=0)):
            rows.append({"disease": disease.upper(), "feature": name,
                         "mean_abs_shap": float(value), "n_people": len(x)})
    return pd.DataFrame(rows)


def main():
    apply_style()
    table = importance()
    table.to_csv(DATA / f"{NAME}.csv", index=False)

    # Same feature order in every panel: largest average importance at the top.
    order = table.groupby("feature").mean_abs_shap.mean().sort_values(ascending=False).index
    labels = {f["name"]: f["label"] for f in F.FEATURES}
    labels["hypertension_dx"] = "Hypertension diagnosis"

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN, 3.0), sharey=True,
                             layout="constrained")
    for ax, disease in zip(axes, DISEASES):
        values = table[table.disease == disease.upper()].set_index("feature").mean_abs_shap
        ax.barh(range(len(order)), values.reindex(order), height=0.7, color=BAR_COLOR,
                edgecolor="black", linewidth=0.6)
        digits = 3 if values.max() < 0.2 else 2
        for y, value in enumerate(values.reindex(order)):
            ax.annotate(f"{value:.{digits}f}", (value, y), xytext=(2, 0),
                        textcoords="offset points", va="center", fontsize=7)
        ax.set_xlim(0, values.max() * 1.35)
        ax.set_title(disease.upper())
        ax.locator_params(axis="x", nbins=3)
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)), [labels[n] for n in order])
    axes[0].set_ylim(len(order) - 0.5, -0.5)
    axes[1].set_xlabel("Mean |SHAP value| (log-odds)")
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
