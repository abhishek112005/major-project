"""Fusion branch: load served V5 (GNN) and V1 (MLP), run them, calibrate, map to risk levels."""
import json
from pathlib import Path

import numpy as np
import torch

from backend.app import settings
from core.metrics import apply_temperature_bias
from core.models import FusionGNN, FusionMLP

DISEASES = ["cvd", "dm", "ckd"]  # graph node order


def _load(path, kind):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["config"]
    if kind == "gnn":
        model = FusionGNN(c["clin_dim"], c["adjacency"], c["d"])
    else:
        model = FusionMLP(c["clin_dim"], c["d"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()


class FusionBranch:
    def __init__(self, models_dir=None):
        d = Path(models_dir or settings.MODELS_DIR)
        self.cfg = json.loads((d / "fusion_config.json").read_text())
        self.gnn = _load(d / "fusion_gnn.pt", "gnn")
        self.mlp = _load(d / "fusion_mlp.pt", "mlp")
        self.T = np.array([self.cfg["temperatures"][f"T_{k}"] for k in DISEASES])
        self.b = np.array([self.cfg["biases"][f"b_{k}"] for k in DISEASES])

    def calibrate(self, logits):
        """p = sigmoid(logit / T + b), per disease column."""
        return apply_temperature_bias(logits, self.T, self.b)

    def level(self, p):
        lv = self.cfg["risk_levels"]
        return "low" if p <= lv["low_max"] else "medium" if p <= lv["medium_max"] else "high"

    @torch.no_grad()
    def predict(self, x_c, x_r=None):
        """x_c: (n, 14) float32; x_r: (n, 1280) or None (learned placeholder is used)."""
        xc = torch.as_tensor(x_c, dtype=torch.float32)
        xr = None if x_r is None else torch.as_tensor(x_r, dtype=torch.float32)
        out = {}
        for name, m in (("gnn", self.gnn), ("mlp", self.mlp)):
            z = m(xc, xr).numpy()
            p = self.calibrate(z)
            out[name] = {"logits": z, "prob": p,
                         "level": [[self.level(v) for v in row] for row in p]}
        return out