"""Write DUMMY artifacts (correct shapes, meaningless weights) matching the contract in BUILD_PLAN section 4.

Lets the backend and frontend be built before real training. versions.json gets "dummy": true.
Never report metrics from these models.
"""
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import features as F  # noqa: E402
from core.graph import NODES, PATHWAY_EDGES, edge_name, pathway_adjacency  # noqa: E402
from core.models import FusionGNN, FusionMLP, ImageEncoder, masked_weighted_bce  # noqa: E402
from core.preprocess import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, TabularPreprocessor  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
OUT = ROOT / cfg["paths"]["models"]
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(cfg["seed"])
torch.manual_seed(cfg["seed"])


def synthetic_people(n=3000):
    """Random people inside the schema ranges, with labels from a made-up logistic rule."""
    df = pd.DataFrame({f["name"]: rng.uniform(f["min"], f["max"], n) if f["type"] == "number"
                       else rng.choice([o["value"] for o in f["options"]], n) for f in F.FEATURES})
    df["age"] = rng.uniform(18, 85, n)
    df["hba1c"] = rng.normal(5.7, 1.0, n).clip(4, 14)
    df["glucose"] = rng.normal(105, 30, n).clip(60, 400)
    df["sbp"] = rng.normal(125, 18, n).clip(90, 220)
    z = {"cvd": 0.06 * (df.age - 55) + 0.03 * (df.sbp - 125) - 1.5,
         "dm": 1.2 * (df.hba1c - 6.0) + 0.04 * (df.bmi - 27) - 1.5,
         "ckd": 0.05 * (df.age - 55) + 0.02 * (df.sbp - 125) + 0.2 * (df.hba1c - 5.7) - 1.5}
    y = {k: (rng.uniform(size=n) < 1 / (1 + np.exp(-v))).astype(int) for k, v in z.items()}
    return df, y


def main():
    df, y = synthetic_people()
    pre = TabularPreprocessor().fit(df)
    Xraw, Xstd = pre.impute_raw(df), pre.transform(df)

    # 1) three tiny XGBoost models, saved as native JSON
    logits = []
    for d in ("cvd", "dm", "ckd"):
        m = xgb.XGBClassifier(n_estimators=40, max_depth=3, learning_rate=0.2,
                              monotone_constraints=F.monotone_vector(d, F.FEATURE_NAMES), random_state=42)
        m.fit(Xraw, y[d])
        m.save_model(OUT / f"nhanes_{d}.json")
        logits.append(m.predict(Xraw, output_margin=True))
    clin = np.hstack([np.stack(logits, 1), Xstd]).astype(np.float32)  # h_c input = 3 logits + features
    clin_dim = clin.shape[1]

    # 2) preprocessor + features
    joblib.dump(pre.to_dict(), OUT / "nhanes_preprocessor.joblib")
    (OUT / "features.json").write_text(F.schema_json())

    # 3) image model (random init, no download) + meta
    img = ImageEncoder(pretrained=False)
    torch.save({"state_dict": img.state_dict(), "arch": "efficientnet_b0", "num_classes": 5}, OUT / "image_model.pt")
    (OUT / "image_meta.json").write_text(json.dumps({
        "input_size": INPUT_SIZE, "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
        "grade_names": ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]}, indent=2))

    # 4) fusion MLP + GNN: a few quick steps on synthetic data (clinical only) so they respond sensibly
    A = pathway_adjacency()
    Y = torch.tensor(np.stack([y["cvd"], y["dm"], y["ckd"]], 1), dtype=torch.float32)
    X = torch.tensor(clin)
    pw = (1 - Y.mean(0)) / Y.mean(0)
    d = cfg["fusion"]["d"]
    mlp = FusionMLP(clin_dim, d)
    gnn = FusionGNN(clin_dim, A, d)
    for model in (mlp, gnn):
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad()
            masked_weighted_bce(model(X), Y, torch.ones_like(Y), pw).backward()
            opt.step()
    base = {"clin_dim": clin_dim, "d": d, "nodes": NODES}
    torch.save({"state_dict": mlp.state_dict(), "config": base}, OUT / "fusion_mlp.pt")
    torch.save({"state_dict": gnn.state_dict(), "config": {**base, "adjacency": A.tolist()}}, OUT / "fusion_gnn.pt")

    # 5) fusion config + versions
    lv = cfg["risk_levels"]
    (OUT / "fusion_config.json").write_text(json.dumps({
        "nodes": NODES, "edges": [edge_name(*e) for e in PATHWAY_EDGES], "d": d,
        "temperatures": {"T_cvd": 1.0, "T_dm": 1.0, "T_ckd": 1.0},
        "biases": {"b_cvd": 0.0, "b_dm": 0.0, "b_ckd": 0.0},  # p = sigmoid(z / T + b)
        "risk_levels": {"low_max": lv["low_max"], "medium_max": lv["medium_max"],
                        "note": "UI display bands only; arbitrary"}}, indent=2))
    import timm
    import sklearn
    try:
        import shap
        shap_v = shap.__version__
    except ImportError:
        shap_v = "not installed"
    (OUT / "versions.json").write_text(json.dumps({
        "dummy": True, "python": platform.python_version(), "torch": torch.__version__,
        "timm": timm.__version__, "xgboost": xgb.__version__, "scikit-learn": sklearn.__version__,
        "shap": shap_v}, indent=2))
    print("Dummy artifacts written to", OUT)


if __name__ == "__main__":
    main()
