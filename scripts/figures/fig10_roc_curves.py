"""Test ROC curves of the standalone NHANES XGBoost models.

Input : see _nhanes.py (saved models, processed NHANES data, results/nhanes_metrics.csv)
Output: figures/fig10_roc_curves.png and figures/data/fig10_roc_curves.csv
"""
import pandas as pd
from sklearn.metrics import roc_curve

from _nhanes import test_predictions
from _style import DATA, SINGLE_COLUMN, apply_style, plt, save

NAME = "fig10_roc_curves"
# disease -> (colour, line style)
STYLES = {"cvd": ("#1F77B4", "-"), "dm": ("#FF7F0E", "-"), "ckd": ("#2CA02C", "-.")}


def main():
    apply_style()
    results = test_predictions()

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN, 3.0), layout="constrained")
    rows = []
    for disease, (color, line) in STYLES.items():
        r = results[disease]
        fpr, tpr, _ = roc_curve(r["y"], r["p"])
        ax.plot(fpr, tpr, color=color, linestyle=line, linewidth=1.4,
                label=f"{disease.upper()} (AUROC {r['auroc']:.3f})")
        rows += [{"disease": disease.upper(), "false_positive_rate": f, "true_positive_rate": t,
                  "auroc": r["auroc"], "n_test": len(r["y"])} for f, t in zip(fpr, tpr)]
        print(f"{disease.upper()} AUROC {r['auroc']:.3f}")
    pd.DataFrame(rows).to_csv(DATA / f"{NAME}.csv", index=False)

    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=0.8)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", frameon=False)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
