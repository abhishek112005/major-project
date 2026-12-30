"""Confusion matrix of the DR grade classifier on the APTOS test split.

Input : models/image_model.pt, models/aptos_embeddings.npz, models/image_meta.json,
        results/aptos_metrics.csv
Output: figures/fig05_confusion.png and figures/data/fig05_confusion.csv

Predictions come from the final layer of the saved checkpoint applied to the
saved embeddings. Cells are shaded by the share of each true grade.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

from _style import DATA, RESULTS, ROOT, SINGLE_COLUMN, apply_style, plt, save

sys.path.insert(0, str(ROOT))
from core.models import ImageEncoder  # noqa: E402

NAME = "fig05_confusion"
MODELS = ROOT / "models"


def test_predictions():
    ck = torch.load(MODELS / "image_model.pt", map_location="cpu", weights_only=True)
    model = ImageEncoder(pretrained=False, num_classes=ck["num_classes"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    saved = np.load(MODELS / "aptos_embeddings.npz")
    test = saved["split"] == "test"
    with torch.no_grad():
        logits = model.net.classifier(torch.from_numpy(saved["embeddings"][test]))
    return saved["grades"][test], logits.argmax(1).numpy()


def check_metrics(true, predicted):
    """The predictions must reproduce the metrics saved at training time."""
    published = pd.read_csv(RESULTS / "aptos_metrics.csv").iloc[0]
    qwk = cohen_kappa_score(true, predicted, weights="quadratic")
    accuracy = accuracy_score(true, predicted)
    assert len(true) == published.n_test
    assert abs(qwk - published.test_qwk) < 0.005, (qwk, published.test_qwk)
    assert abs(accuracy - published.test_accuracy) < 0.005, (accuracy, published.test_accuracy)
    print(f"check passed: n = {len(true)}, QWK {qwk:.4f}, accuracy {accuracy:.4f}")


def main():
    apply_style()
    names = json.loads((MODELS / "image_meta.json").read_text())["grade_names"]
    true, predicted = test_predictions()
    check_metrics(true, predicted)

    counts = confusion_matrix(true, predicted, labels=range(5))
    share = counts / counts.sum(axis=1, keepdims=True)
    pd.DataFrame([{"true_grade": i, "predicted_grade": j, "count": int(counts[i, j]),
                   "row_fraction": share[i, j]}
                  for i in range(5) for j in range(5)]).to_csv(DATA / f"{NAME}.csv", index=False)

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN, 3.0), layout="constrained")
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{counts[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if share[i, j] > 0.5 else "black")
    short = [n.replace("Proliferative", "Prolif.") for n in names]
    ax.set_xticks(range(5), short, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(5), [f"{n} ({total})" for n, total in zip(short, counts.sum(axis=1))])
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade (n)")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.66, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0%", "50%", "100%"])
    bar.set_label("Share of true grade")
    bar.outline.set_visible(False)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
