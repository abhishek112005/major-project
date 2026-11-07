"""Train V0a, V0b, V1-V5 x 5 seeds x both pairing modes. Saves per-run predictions and the served checkpoints.

Run: python training/06_fusion_train.py [--seeds 42 43] [--pairings dm_conditioned] [--out-models DIR]
Outputs:
  results/preds/{pairing}__{variant}__seed{seed}.npz   val/test logits + labels (NaN = missing label)
  results/fusion_runs.csv                              one row per run: best val mean AUROC, epochs
  models/fusion_gnn.pt (best-seed V5), models/fusion_mlp.pt (best-seed V1), models/fusion_config.json
Best seed = highest VALIDATION mean AUROC (never the test set). Served checkpoints come from the primary
`dm_conditioned` pairing (see README: image benefit for DM there is an artifact of the simulation).
Calibration (temperature + bias per disease) is fit on labelled validation logits of the served V5 checkpoint.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import fusion as FU  # noqa: E402
from core.artifacts import register_real  # noqa: E402
from core.graph import NODES, PATHWAY_EDGES, edge_name  # noqa: E402
from core.metrics import fit_temperature_bias  # noqa: E402
from core.notes import BANNER, SIMULATION_NOTE  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
PROC, RESULTS = ROOT / cfg["paths"]["data_processed"], ROOT / cfg["paths"]["results"]


def save_ckpt(path, run, clin_dim, d):
    conf = {"clin_dim": clin_dim, "d": d, "nodes": NODES}
    if run["adjacency"] is not None:
        conf["adjacency"] = run["adjacency"].tolist()
    torch.save({"state_dict": run["model"].state_dict(), "config": conf}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg["seeds_ablation"])
    ap.add_argument("--pairings", nargs="+", default=cfg["pairing"]["modes"])
    ap.add_argument("--out-models", default=str(ROOT / cfg["paths"]["models"]))
    ap.add_argument("--variants", nargs="+", default=list(FU.VARIANTS))
    a = ap.parse_args()
    out_models = Path(a.out_models)
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    emb = np.load(ROOT / cfg["paths"]["models"] / "aptos_embeddings.npz")["embeddings"]
    fcfg = cfg["fusion"]
    rows, best = [], {}  # best[(variant)] for the primary pairing
    for pairing in a.pairings:
        data = FU.load_data(PROC / "nhanes_clinical_inputs.csv", PROC / f"pairs_{pairing}.csv", emb)
        for variant in a.variants:
            for seed in a.seeds:
                t0 = time.time()
                r = FU.train_run(variant, seed, data, fcfg)
                np.savez_compressed(RESULTS / "preds" / f"{pairing}__{variant}__seed{seed}.npz",
                                    val_logits=r["val_logits"], val_y=r["val_y"],
                                    test_logits=r["test_logits"], test_y=r["test_y"])
                rows.append({"pairing": pairing, "variant": variant, "seed": seed,
                             "best_val_mean_auroc": r["best_val_auroc"], "epochs": r["epochs"]})
                print(f"{pairing:14s} {variant:18s} seed={seed} val_mean_AUROC={r['best_val_auroc']:.4f} "
                      f"epochs={r['epochs']} ({time.time() - t0:.0f}s)", flush=True)
                if pairing == "dm_conditioned" and variant in ("V1_mlp", "V5_gnn_pathway"):
                    if variant not in best or r["best_val_auroc"] > best[variant][1]["best_val_auroc"]:
                        best[variant] = (seed, r)
    pd.DataFrame(rows).to_csv(RESULTS / "fusion_runs.csv", index=False)

    if "V5_gnn_pathway" in best and "V1_mlp" in best:
        out_models.mkdir(parents=True, exist_ok=True)
        clin_dim = len(FU.clinical_columns())
        s5, r5 = best["V5_gnn_pathway"]
        s1, r1 = best["V1_mlp"]
        save_ckpt(out_models / "fusion_gnn.pt", r5, clin_dim, fcfg["d"])
        save_ckpt(out_models / "fusion_mlp.pt", r1, clin_dim, fcfg["d"])
        # temperature + bias per disease from labelled validation logits of the served V5 checkpoint
        T, B = {}, {}
        for k, dz in enumerate(FU.DISEASES):
            ok = ~np.isnan(r5["val_y"][:, k])
            T[f"T_{dz}"], B[f"b_{dz}"] = fit_temperature_bias(r5["val_y"][ok, k], r5["val_logits"][ok, k])
        lv = cfg["risk_levels"]
        (out_models / "fusion_config.json").write_text(json.dumps({
            "nodes": NODES, "edges": [edge_name(*e) for e in PATHWAY_EDGES], "d": fcfg["d"],
            "temperatures": T, "biases": B, "calibration": "p = sigmoid(logit / T + b), fit on labelled validation",
            "served_pairing": "dm_conditioned", "simulation_note": SIMULATION_NOTE, "banner": BANNER, "served_seeds": {"V5_gnn_pathway": s5, "V1_mlp": s1},
            "risk_levels": {"low_max": lv["low_max"], "medium_max": lv["medium_max"],
                            "note": "UI display bands only; arbitrary"}}, indent=2))
        if out_models.resolve() == (ROOT / cfg["paths"]["models"]).resolve():
            register_real(out_models, ["fusion_gnn.pt", "fusion_mlp.pt", "fusion_config.json"])
        print(f"served checkpoints: V5 seed {s5}, V1 seed {s1}")


if __name__ == "__main__":
    main()
