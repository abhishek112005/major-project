"""Grad-CAM examples, one APTOS test image per DR grade.

Input : models/image_model.pt, models/aptos_embeddings.npz, models/image_meta.json,
        results/aptos_metrics.csv and results/gradcam_grade*_img*.png
        (the left half of each PNG is the exact 224 x 224 model input)
Output: figures/fig04_gradcam.png and figures/data/fig04_gradcam.csv

The images are the first test image of each grade, as chosen by
training/04_aptos_image.py. The overlays are recomputed here with a colour-blind
safe colour map. Nothing is trained.
"""
import json
import re
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from matplotlib.cm import ScalarMappable
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.metrics import accuracy_score, cohen_kappa_score

from _style import DATA, DOUBLE_COLUMN, RESULTS, ROOT, apply_style, plt, save

sys.path.insert(0, str(ROOT))
from core.models import ImageEncoder  # noqa: E402
from core.preprocess import normalise  # noqa: E402

NAME = "fig04_gradcam"
MODELS = ROOT / "models"


def load_model():
    ck = torch.load(MODELS / "image_model.pt", map_location="cpu", weights_only=True)
    model = ImageEncoder(pretrained=False, num_classes=ck["num_classes"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def check_test_metrics(model, saved):
    """The head applied to the saved embeddings must reproduce the test metrics."""
    test = saved["split"] == "test"
    with torch.no_grad():
        logits = model.net.classifier(torch.from_numpy(saved["embeddings"][test]))
    predicted, true = logits.argmax(1).numpy(), saved["grades"][test]
    published = pd.read_csv(RESULTS / "aptos_metrics.csv").iloc[0]
    qwk = cohen_kappa_score(true, predicted, weights="quadratic")
    accuracy = accuracy_score(true, predicted)
    assert abs(qwk - published.test_qwk) < 0.005, (qwk, published.test_qwk)
    assert abs(accuracy - published.test_accuracy) < 0.005, (accuracy, published.test_accuracy)
    print(f"check passed: test QWK {qwk:.4f}, accuracy {accuracy:.4f}")


def analyse(model, saved, path):
    """Prediction and Grad-CAM overlay for one saved example."""
    grade, index = map(int, re.match(r"gradcam_grade(\d)_img(\d+)", path.stem).groups())
    image = np.array(Image.open(path).convert("RGB"))[:, :224]
    x = torch.from_numpy(normalise(image))[None]
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].numpy()
        embedding = model.embed(x)[0].numpy()
    # Make sure this is the same image as row `index` of the saved embeddings.
    assert np.abs(embedding - saved["embeddings"][index]).max() < 0.05, path.name
    assert saved["grades"][index] == grade and saved["split"][index] == "test"

    with GradCAM(model=model, target_layers=[model.net.blocks[-1]]) as cam:
        heat = cam(input_tensor=x, targets=None)[0]  # None = predicted class
    overlay = show_cam_on_image(image.astype(np.float32) / 255.0, heat, use_rgb=True,
                                colormap=cv2.COLORMAP_VIRIDIS)
    predicted = int(probs.argmax())
    row = {"true_grade": grade, "predicted_grade": predicted,
           "predicted_probability": float(probs[predicted]),
           "image_index": index, "id_code": str(saved["ids"][index])}
    return row, image, overlay


def main():
    apply_style()
    torch.manual_seed(42)
    model = load_model()
    saved = dict(np.load(MODELS / "aptos_embeddings.npz"))
    names = json.loads((MODELS / "image_meta.json").read_text())["grade_names"]
    check_test_metrics(model, saved)

    paths = sorted(RESULTS.glob("gradcam_grade*_img*.png"))
    assert len(paths) == 5, "expected one saved example per grade"
    examples = [analyse(model, saved, p) for p in paths]
    pd.DataFrame([row for row, _, _ in examples]).to_csv(DATA / f"{NAME}.csv", index=False)

    fig, axes = plt.subplots(2, 5, figsize=(DOUBLE_COLUMN, 3.2), layout="constrained")
    for col, (row, image, overlay) in enumerate(examples):
        axes[0, col].imshow(image)
        axes[1, col].imshow(overlay)
        axes[0, col].set_title(f"{row['true_grade']}: {names[row['true_grade']]}", fontsize=8)
        axes[1, col].set_xlabel(f"Predicted {row['predicted_grade']} "
                                f"(p = {row['predicted_probability']:.2f})")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0, 0].set_ylabel("Input")
    axes[1, 0].set_ylabel("Grad-CAM")

    bar = fig.colorbar(ScalarMappable(cmap="viridis"), ax=axes[1], orientation="horizontal",
                       shrink=0.35, aspect=30, pad=0.04, ticks=[0, 1])
    bar.ax.set_xticklabels(["Low", "High"])
    bar.outline.set_visible(False)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
