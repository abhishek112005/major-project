"""Test confusion matrices of the standalone NHANES XGBoost models.

Input : see _nhanes.py. The threshold is the Youden J threshold chosen on the
        validation split; nothing is chosen on test data.
Output: figures/fig11_confusion_diseases.png and
        figures/data/fig11_confusion_diseases.csv
"""
import pandas as pd
from sklearn.metrics import confusion_matrix

from _nhanes import DISEASES, test_predictions
from _style import DATA, SINGLE_COLUMN, apply_style, plt, save

NAME = "fig11_confusion_diseases"
CLASSES = ["Negative", "Positive"]


def main():
    apply_style()
    results = test_predictions()

    fig, axes = plt.subplots(3, 1, figsize=(SINGLE_COLUMN, 4.6), layout="constrained")
    rows = []
    for ax, disease in zip(axes, DISEASES):
        r = results[disease]
        counts = confusion_matrix(r["y"], r["p"] >= r["threshold"], labels=[0, 1])
        share = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect=0.5)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i, j]}\n{share[i, j]:.1%}", ha="center", va="center",
                        fontsize=8, color="white" if share[i, j] > 0.5 else "black")
                rows.append({"disease": disease.upper(), "true": CLASSES[i],
                             "predicted": CLASSES[j], "count": int(counts[i, j]),
                             "row_fraction": share[i, j], "threshold": r["threshold"]})
        ax.set_title(disease.upper())
        ax.set_xticks([0, 1], CLASSES)
        ax.set_yticks([0, 1], CLASSES)
        ax.set_ylabel("True")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        print(f"{disease.upper()}: sensitivity {r['sensitivity']:.3f}, "
              f"specificity {r['specificity']:.3f}, threshold {r['threshold']:.3f}")
    axes[-1].set_xlabel("Predicted")
    bar = fig.colorbar(image, ax=axes, shrink=0.5, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    pd.DataFrame(rows).to_csv(DATA / f"{NAME}.csv", index=False)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
