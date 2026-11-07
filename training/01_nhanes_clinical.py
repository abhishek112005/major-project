"""NHANES clinical models: labels -> split -> preprocess -> 3 XGBoost models (+OOF logits) -> SHAP -> metrics.

Run: python training/01_nhanes_clinical.py   (needs data/processed/nhanes_merged.csv from scripts/download_data.py)
Outputs: models/nhanes_{cvd,dm,ckd}.json, models/nhanes_preprocessor.joblib, models/features.json,
         data/processed/nhanes_clinical_inputs.csv (fusion input for Phase 4), results/nhanes_metrics.csv,
         results/shap_nhanes_*.png, results/nhanes_label_counts.csv
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import features as F  # noqa: E402
from core.clinical import fit_with_early_stopping, oof_for_all  # noqa: E402
from core.metrics import all_metrics, apply_temperature, fit_temperature, youden_threshold  # noqa: E402
from core.nhanes import build_table, missing_report  # noqa: E402
from core.preprocess import TabularPreprocessor  # noqa: E402
from core.splits import combined_label_strata, stratified_split  # noqa: E402

cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
SEED = cfg["seed"]
MODELS, RESULTS, PROC = ROOT / cfg["paths"]["models"], ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["data_processed"]
DISEASES = ["cvd", "dm", "ckd"]


def main():
    for p in (MODELS, RESULTS, PROC):
        p.mkdir(exist_ok=True, parents=True)
    raw = pd.read_csv(PROC / "nhanes_merged.csv")
    dm_mode = cfg["labels"]["dm_label_mode"]
    table = build_table(raw, cfg["labels"]["adult_min_age"], dm_mode)

    # --- class balance / missing labels ---
    rep = missing_report(table)
    print(f"Adults: {len(table)}  (dm_label_mode={dm_mode})")
    print(rep.to_string(index=False))
    rep.to_csv(RESULTS / "nhanes_label_counts.csv", index=False)

    # --- split by person ---
    table["split"] = stratified_split(combined_label_strata(table), SEED)
    tr = table["split"] == "train"
    print(table["split"].value_counts().to_dict())

    # --- preprocessing (fit on TRAIN only) ---
    pre = TabularPreprocessor().fit(table[tr])
    Xraw, Xstd = pre.impute_raw(table), pre.transform(table)

    out = table[["SEQN", "split"] + DISEASES].copy()
    metric_rows, models = [], {}
    for d in DISEASES:
        names = F.features_for(d, dm_mode)
        cols = [pre.columns.index(n) for n in names]
        mono = F.monotone_vector(d, names)
        y = table[d].to_numpy()
        lab = ~np.isnan(y)
        Xd = Xraw[:, cols]
        idx = {s: np.where((table["split"] == s).to_numpy())[0] for s in ("train", "val", "test")}
        tr_l, va_l, te_l = [i[lab[i]] for i in (idx["train"], idx["val"], idx["test"])]

        model = fit_with_early_stopping(Xd[tr_l], y[tr_l].astype(int), Xd[va_l], y[va_l].astype(int), mono, SEED)
        n_rounds = model.best_iteration + 1
        model.save_model(MODELS / f"nhanes_{d}.json")
        models[d] = (model, names, cols)

        # logits for fusion: OOF on train, full-train model on val/test
        logit = model.predict(Xd, output_margin=True)
        logit[idx["train"]] = oof_for_all(Xd[idx["train"]], y[idx["train"]], mono, n_rounds, SEED)
        out[f"logit_{d}"] = logit

        # --- test metrics before/after temperature scaling ---
        yv, zv, yt, zt = y[va_l].astype(int), logit[va_l], y[te_l].astype(int), logit[te_l]
        # XGBoost margins from a scale_pos_weight model are not calibrated probabilities; T is fit on val
        thr = youden_threshold(yv, 1 / (1 + np.exp(-zv)))
        T = fit_temperature(yv, zv)
        for tag, p, t in (("raw", 1 / (1 + np.exp(-zt)), thr), ("temp_scaled", apply_temperature(zt, T), None)):
            # Youden threshold was chosen on raw val probs; for scaled probs recompute on scaled val probs
            t = youden_threshold(yv, apply_temperature(zv, T)) if tag == "temp_scaled" else thr
            metric_rows.append({"disease": d, "calibration": tag, "n_test": len(yt), "n_test_pos": int(yt.sum()),
                                "T": T, **all_metrics(yt, p, t)})
        print(f"{d}: test AUROC={metric_rows[-2]['auroc']:.3f}  T={T:.2f}  rounds={n_rounds}")

    pd.DataFrame(metric_rows).to_csv(RESULTS / "nhanes_metrics.csv", index=False)

    # --- fusion input table (Phase 4): standardised features + 3 logits ---
    for j, n in enumerate(pre.columns):
        out[f"z_{n}"] = Xstd[:, j]
    out.to_csv(PROC / "nhanes_clinical_inputs.csv", index=False)

    # --- artifacts ---
    joblib.dump(pre.to_dict(), MODELS / "nhanes_preprocessor.joblib")
    (MODELS / "features.json").write_text(F.schema_json())
    _mark_tabular_real()

    # --- SHAP summaries (clinical sub-model only) on a test sample ---
    te = (table["split"] == "test").to_numpy()
    for d, (model, names, cols) in models.items():
        Xs = pd.DataFrame(Xraw[te][:, cols], columns=names)
        sv = shap.TreeExplainer(model).shap_values(Xs)
        plt.figure()
        shap.summary_plot(sv, Xs, show=False)
        plt.title(f"SHAP: {d.upper()} (NHANES clinical sub-model)")
        plt.tight_layout()
        plt.savefig(RESULTS / f"shap_nhanes_{d}.png", dpi=120)
        plt.close()
    print("Done. Metrics ->", RESULTS / "nhanes_metrics.csv")


def _mark_tabular_real():
    """Real tabular artifacts now sit in models/. Keep dummy=True until fusion/image are real too."""
    vp = MODELS / "versions.json"
    v = json.loads(vp.read_text()) if vp.exists() else {"dummy": True}
    import shap as _s, xgboost as _x, sklearn as _k
    v.update({"tabular_real": True, "xgboost": _x.__version__, "scikit-learn": _k.__version__, "shap": _s.__version__})
    vp.write_text(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
