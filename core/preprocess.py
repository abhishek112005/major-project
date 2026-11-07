"""Tabular and image preprocessing shared by training and backend.

Tabular: median/mode imputation + standardisation, fit on the TRAIN split only.
Image: crop black borders, resize 224x224, ImageNet normalisation.
"""
import numpy as np
import pandas as pd

from core.features import CATEGORICAL, FEATURE_NAMES, NUMERIC

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 224


class TabularPreprocessor:
    """Impute (train medians; mode for categoricals) then standardise numeric columns."""

    def __init__(self, columns=None):
        self.columns = list(columns or FEATURE_NAMES)  # column order is part of the contract
        self.fill = {}
        self.mean = {}
        self.std = {}

    def fit(self, df: pd.DataFrame):
        for c in self.columns:
            self.fill[c] = float(df[c].mode().iloc[0]) if c in CATEGORICAL else float(df[c].median())
        filled = self._impute(df)
        for c in self.columns:
            if c in NUMERIC:
                self.mean[c] = float(filled[c].mean())
                self.std[c] = float(filled[c].std(ddof=0)) or 1.0
        return self

    def to_dict(self):
        """Plain-dict form (medians, scaler, column order) so the joblib file has no class dependency."""
        return {"columns": self.columns, "fill": self.fill, "mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d):
        p = cls(d["columns"])
        p.fill, p.mean, p.std = d["fill"], d["mean"], d["std"]
        return p

    def _impute(self, df):
        return df[self.columns].astype(float).fillna(self.fill)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Standardised matrix (n, n_features) in self.columns order. Categoricals stay as codes."""
        X = self._impute(df).copy()
        for c in self.columns:
            if c in NUMERIC:
                X[c] = (X[c] - self.mean[c]) / self.std[c]
        return X.to_numpy(dtype=np.float32)

    def impute_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Imputed but unscaled values (what XGBoost sees)."""
        return self._impute(df).to_numpy(dtype=np.float32)


def crop_black_borders(img: np.ndarray, thresh=10) -> np.ndarray:
    """img: HxWx3 uint8. Crop rows/cols that are nearly black (fundus photos have dark margins)."""
    mask = img.max(axis=2) > thresh
    if not mask.any():
        return img
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def preprocess_image(pil_img, size=INPUT_SIZE) -> np.ndarray:
    """PIL image -> float32 array (3, size, size), normalised. Also see `to_display_rgb`."""
    return normalise(to_display_rgb(pil_img, size))


def to_display_rgb(pil_img, size=INPUT_SIZE) -> np.ndarray:
    """Cropped + resized uint8 RGB (size, size, 3). Used for Grad-CAM overlays."""
    from PIL import Image
    arr = crop_black_borders(np.asarray(pil_img.convert("RGB")))
    return np.asarray(Image.fromarray(arr).resize((size, size), Image.BILINEAR))


def normalise(rgb_uint8: np.ndarray) -> np.ndarray:
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return x.transpose(2, 0, 1)
