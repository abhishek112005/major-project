"""Cleaning + benchmark runner for the two Kaggle datasets. BENCHMARKS ONLY: not served in the app."""
import numpy as np
import pandas as pd


def clean_cvd(df: pd.DataFrame) -> pd.DataFrame:
    """sulianova cardiovascular data: age days->years, BMI, drop impossible BP/BMI, de-duplicate."""
    d = df.drop(columns=["id"], errors="ignore").drop_duplicates().copy()
    d["age"] = d["age"] / 365.25
    d["bmi"] = d["weight"] / (d["height"] / 100.0) ** 2
    d = d[d["ap_hi"].between(70, 250) & d["ap_lo"].between(40, 150) & (d["ap_hi"] > d["ap_lo"])]
    d = d[d["bmi"].between(12, 70)]
    return d.drop(columns=["height", "weight"]).reset_index(drop=True)


SMOKING_MAP = {"never": 0, "No Info": 0, "former": 1, "not current": 1, "ever": 1, "current": 2}


def clean_dm(df: pd.DataFrame) -> pd.DataFrame:
    """iammustafatz diabetes data: de-duplicate, encode sex/smoking, drop impossible BMI."""
    d = df.drop_duplicates().copy()
    d = d[d["gender"].isin(["Male", "Female"])]
    d["gender"] = (d["gender"] == "Female").astype(int)
    d["smoking_history"] = d["smoking_history"].map(SMOKING_MAP).fillna(0).astype(int)
    d = d[d["bmi"].between(12, 70)]
    return d.reset_index(drop=True)


def run_benchmark(df, target, increasing, name, results_dir, seed=42):
    """Split 70/15/15, train XGBoost, write metrics CSV + SHAP PNG. Returns the metrics DataFrame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from core.clinical import fit_with_early_stopping
    from core.metrics import all_metrics, apply_temperature, fit_temperature, youden_threshold
    from core.splits import stratified_split

    split = stratified_split(df[target].astype(int).astype(str).to_numpy(), seed)
    X = df.drop(columns=[target])
    y = df[target].to_numpy().astype(int)
    mono = tuple(1 if c in increasing else 0 for c in X.columns)
    tr, va, te = (split == s for s in ("train", "val", "test"))
    model = fit_with_early_stopping(X[tr], y[tr], X[va], y[va], mono, seed)
    zv, zt = model.predict(X[va], output_margin=True), model.predict(X[te], output_margin=True)
    T = fit_temperature(y[va], zv)
    rows = []
    for tag, pv, pt in (("raw", 1 / (1 + np.exp(-zv)), 1 / (1 + np.exp(-zt))),
                        ("temp_scaled", apply_temperature(zv, T), apply_temperature(zt, T))):
        rows.append({"dataset": name, "calibration": tag, "n_test": int(te.sum()), "T": T,
                     **all_metrics(y[te], pt, youden_threshold(y[va], pv))})
    out = pd.DataFrame(rows)
    out.to_csv(f"{results_dir}/{name}_metrics.csv", index=False)

    sv = shap.TreeExplainer(model).shap_values(X[te].iloc[:2000])
    plt.figure()
    shap.summary_plot(sv, X[te].iloc[:2000], show=False)
    plt.title(f"SHAP: {name} (benchmark)")
    plt.tight_layout()
    plt.savefig(f"{results_dir}/shap_{name}.png", dpi=120)
    plt.close()
    return out
