"""Fusion data loading and one training run (used by training/06_fusion_train.py and by tests).

Clinical input h_c (14-d) = 3 out-of-fold XGBoost logits [cvd, dm, ckd] + 11 standardised features.
Variants differ only in the adjacency, the model class, or which modality is shown (BUILD_PLAN 3.3).
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from core.features import FEATURE_NAMES
from core.graph import NODES, get_adjacency
from core.models import FusionGNN, FusionMLP, masked_weighted_bce

DISEASES = [n.lower() for n in NODES]  # cvd, dm, ckd (same order as the graph nodes)

# variant -> (model class, graph variant, image mode). image mode: both | clinical_only | image_only
VARIANTS = {
    "V0a_clinical_only": ("gnn", "pathway", "clinical_only"),
    "V0b_image_only": ("gnn", "pathway", "image_only"),
    "V1_mlp": ("mlp", None, "both"),
    "V2_gnn_self": ("gnn", "self", "both"),
    "V3_gnn_random": ("gnn", "random", "both"),
    "V4_gnn_full": ("gnn", "full", "both"),
    "V5_gnn_pathway": ("gnn", "pathway", "both"),
}


def clinical_columns():
    return [f"logit_{d}" for d in DISEASES] + [f"z_{n}" for n in FEATURE_NAMES]


def load_data(clin_csv, pairs_csv, embeddings):
    """Dict split -> tensors {x_c (n,14), x_r (n,1280), y (n,3) with NaN for missing}."""
    clin = pd.read_csv(clin_csv)
    pairs = pd.read_csv(pairs_csv)
    assert (clin["SEQN"].values == pairs["SEQN"].values).all()
    data = {}
    for s in ("train", "val", "test"):
        m = (clin["split"] == s).to_numpy()
        data[s] = {"x_c": torch.tensor(clin.loc[m, clinical_columns()].to_numpy(), dtype=torch.float32),
                   "x_r": torch.tensor(embeddings[pairs.loc[m, "image_idx"].to_numpy()], dtype=torch.float32),
                   "y": torch.tensor(clin.loc[m, DISEASES].to_numpy(), dtype=torch.float32)}
    return data


def build_model(variant, clin_dim, seed, d=64, dropout=0.2):
    kind, graph, _ = VARIANTS[variant]
    if kind == "mlp":
        return FusionMLP(clin_dim, d, dropout), None
    A = get_adjacency(graph, seed)
    return FusionGNN(clin_dim, A, d, dropout), A


def _forward(model, batch, image_mode, p_c=0.0, p_r=0.0):
    x_c, x_r = batch["x_c"], batch["x_r"]
    B = x_c.shape[0]
    if image_mode == "clinical_only":  # image replaced by its placeholder
        return model(x_c, None)
    if image_mode == "image_only":  # clinical replaced by its placeholder
        return model(x_c, x_r, has_c=torch.zeros(B, dtype=torch.bool))
    return model(x_c, x_r, p_drop_c=p_c, p_drop_r=p_r)


def mean_auroc(y, logits):
    """Mean AUROC over diseases, using only labelled rows of each disease."""
    aucs = []
    for k in range(y.shape[1]):
        ok = ~np.isnan(y[:, k])
        if ok.sum() > 0 and len(np.unique(y[ok, k])) == 2:
            aucs.append(roc_auc_score(y[ok, k], logits[ok, k]))
    return float(np.mean(aucs))


@torch.no_grad()
def predict_logits(model, split, image_mode):
    model.eval()
    return _forward(model, split, image_mode).numpy()


def train_run(variant, seed, data, fcfg):
    """Train one variant/seed. Returns dict with the best model, val/test logits and labels."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    image_mode = VARIANTS[variant][2]
    model, A = build_model(variant, data["train"]["x_c"].shape[1], seed, fcfg["d"], fcfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=fcfg["lr"], weight_decay=fcfg["weight_decay"])
    ytr = data["train"]["y"]
    n_pos, n_neg = (ytr == 1).sum(0).float(), (ytr == 0).sum(0).float()
    omega = n_neg / n_pos.clamp(min=1)  # omega_k computed on the TRAIN split only
    use_drop = image_mode == "both"
    p_c, p_r = (fcfg["p_drop_clinical"], fcfg["p_drop_image"]) if use_drop else (0.0, 0.0)
    n, bs = len(ytr), fcfg["batch_size"]
    best, bad, epochs_run = {"auc": -1.0, "state": None}, 0, 0
    for ep in range(fcfg["max_epochs"]):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            batch = {k: v[b] for k, v in data["train"].items()}
            mask = (~torch.isnan(batch["y"])).float()
            opt.zero_grad()
            loss = masked_weighted_bce(_forward(model, batch, image_mode, p_c, p_r), batch["y"], mask, omega)
            loss.backward()
            opt.step()
        epochs_run = ep + 1
        auc = mean_auroc(data["val"]["y"].numpy(), predict_logits(model, data["val"], image_mode))
        if auc > best["auc"]:
            best, bad = {"auc": auc, "state": {k: v.clone() for k, v in model.state_dict().items()}}, 0
        else:
            bad += 1
            if bad >= fcfg["patience"]:
                break
    model.load_state_dict(best["state"])
    return {"model": model, "adjacency": A, "best_val_auroc": best["auc"], "epochs": epochs_run,
            "val_logits": predict_logits(model, data["val"], image_mode), "val_y": data["val"]["y"].numpy(),
            "test_logits": predict_logits(model, data["test"], image_mode), "test_y": data["test"]["y"].numpy()}
