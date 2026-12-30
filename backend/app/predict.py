"""Prediction service: ties the clinical, fusion, SHAP and image branches together."""
import pandas as pd
import torch

from backend.app.clinical import ClinicalBranch, validate
from backend.app.explain import SCOPE_NOTE, ShapExplainer
from backend.app.fusion import DISEASES, FusionBranch
from backend.app.image import ImageBranch
from core.features import FEATURE_NAMES
from core.notes import BANNER, SIMULATION_NOTE

EDGE_NOTE = ("Edge influence = change in the target disease logit of the served graph model when that edge is "
             "removed. It describes the model's behaviour, not a causal effect between diseases.")
MLP_NOTE = "Comparison only. Calibration was fitted on the graph model, not on this MLP."
IMAGE_NOTE = "The image branch expects a retinal fundus photograph (PNG or JPEG)."


class Service:
    def __init__(self):
        self.clinical = ClinicalBranch()
        self.fusion = FusionBranch()
        self.shap = ShapExplainer(self.clinical)
        self.image = ImageBranch()

    def predict(self, inputs, pil_image=None):
        vals = validate(inputs)
        df = pd.DataFrame([vals], columns=FEATURE_NAMES)
        x_c, clinical_margins = self.clinical.fusion_input(df)

        img, emb = None, None
        if pil_image is not None:
            img = self.image.analyse(pil_image)
            emb = img.pop("embedding")[None]
            img["expected_input"] = IMAGE_NOTE

        res = self.fusion.predict(x_c, emb)
        g, m = res["gnn"], res["mlp"]
        risks = {}
        for k, d in enumerate(DISEASES):
            raw_logit = float(g["logits"][0, k])
            temperature, bias = float(self.fusion.T[k]), float(self.fusion.b[k])
            calibrated_logit = raw_logit / temperature + bias
            risks[d] = {
                "probability": float(g["prob"][0, k]), "level": g["level"][0][k],
                "clinical_logit": float(clinical_margins[0, k]),
                "fusion_logit": raw_logit, "temperature": temperature, "bias": bias,
                "calibrated_logit": calibrated_logit,
            }
        if img is not None:
            risks["dm"]["simulation_note"] = SIMULATION_NOTE
        mlp = {d: {"probability": float(m["prob"][0, k]), "level": m["level"][0][k]}
               for k, d in enumerate(DISEASES)}

        xc = torch.as_tensor(x_c, dtype=torch.float32)
        xr = None if emb is None else torch.as_tensor(emb, dtype=torch.float32)
        infl = {f"{s}->{t}": float(v[0]) for (s, t), v in self.fusion.gnn.edge_influence(xc, xr).items()}
        order = self.fusion.cfg["edges"]
        top = max((abs(v) for v in infl.values()), default=0.0) or 1.0
        edges = [{"edge": e, "source": e.split("->")[0], "target": e.split("->")[1],
                  "delta_logit": infl[e], "relative_strength": abs(infl[e]) / top}
                 for e in order if e in infl]

        return {"banner": BANNER, "simulation_note": SIMULATION_NOTE,
                "modalities_used": {"clinical": True, "image": img is not None,
                                    "image_placeholder_used": img is None},
                "primary_model": "V5_gnn_pathway",
                "calibration_formula": "probability = sigmoid(fusion_logit / temperature + bias)",
                "risks": risks,
                "mlp_comparison": {"model": "V1_mlp", "note": MLP_NOTE, "risks": mlp},
                "shap": {"scope_note": SCOPE_NOTE, "top_features": self.shap.top_features(df, k=5)},
                "image": img,
                "edge_influences": {"note": EDGE_NOTE, "edges": edges}}
