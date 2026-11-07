"""SHAP for the clinical XGBoost sub-models (explains the XGBoost margin, not the fused output)."""
import numpy as np
import pandas as pd
import shap

from core.features import FEATURE_NAMES, FEATURES

LABELS = {f["name"]: f["label"] for f in FEATURES}
SCOPE_NOTE = ("SHAP values explain the clinical XGBoost sub-model for each disease. "
              "They do not explain the fused GNN output or the image branch.")


class ShapExplainer:
    def __init__(self, branch):
        self.branch = branch
        self.expl = {d: shap.TreeExplainer(m) for d, m in branch.models.items()}

    def top_features(self, df, k=5):
        """df: one-row DataFrame with the 11 features. Returns {disease: [top-k features by |SHAP|]}."""
        X = self.branch.pre.impute_raw(df)
        out = {}
        for d, e in self.expl.items():
            cols = self.branch.cols[d]
            names = [FEATURE_NAMES[c] for c in cols]
            sv = np.asarray(e.shap_values(pd.DataFrame(X[:, cols], columns=names)))[0]
            order = np.argsort(-np.abs(sv))[:k]
            out[d] = [{"feature": names[i], "label": LABELS[names[i]],
                       "value": float(X[0, cols[i]]), "shap": float(sv[i])} for i in order]
        return out