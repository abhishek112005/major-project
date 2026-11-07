import numpy as np
import pandas as pd

from core import features as F
from core.kaggle import clean_cvd, clean_dm, run_benchmark
from core.nhanes import build_features, build_table
from core.preprocess import TabularPreprocessor
from core.splits import combined_label_strata, stratified_split

LABEL_COLUMNS = {"cvd", "dm", "ckd", "egfr", "uacr", "DIQ010", "LBXSCR", "URDACT", "URXUMA", "URXUCR", "LBXSBU",
                 "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"}


def toy_raw(n=400, seed=0):
    """Fake raw NHANES columns with the real variable names."""
    r = np.random.default_rng(seed)
    d = {"SEQN": np.arange(n), "RIDAGEYR": r.integers(10, 85, n), "RIAGENDR": r.integers(1, 3, n),
         "BMXBMI": r.normal(28, 5, n), "LBXGH": r.normal(5.6, 0.8, n), "LBXGLU": r.normal(100, 20, n),
         "LBXTC": r.normal(190, 30, n), "LBDHDD": r.normal(50, 10, n), "SMQ020": r.integers(1, 3, n),
         "SMQ040": r.integers(1, 4, n), "BPQ020": r.integers(1, 3, n), "DIQ010": r.integers(1, 4, n),
         "LBXSCR": r.normal(0.9, 0.25, n).clip(0.3), "URDACT": r.exponential(15, n)}
    for i in (1, 2, 3):
        d[f"BPXOSY{i}"], d[f"BPXODI{i}"] = r.normal(120, 15, n), r.normal(78, 9, n)
    for c in "BCDEF":
        d[f"MCQ160{c}"] = r.choice([1, 2], n, p=[0.05, 0.95])
    return pd.DataFrame(d)


def test_feature_lists_have_no_label_defining_columns():
    for mode in ("diagnosed_only", "composite"):
        for d in ("cvd", "dm", "ckd"):
            assert not (set(F.features_for(d, mode)) & LABEL_COLUMNS)
    t = build_table(toy_raw())
    feats = [c for c in t.columns if c not in ("SEQN", "cvd", "dm", "ckd")]
    assert feats == F.FEATURE_NAMES  # the feature table has exactly the schema, no renal columns


def test_adults_only_and_unique_persons():
    raw = toy_raw()
    t = build_table(pd.concat([raw, raw.iloc[:20]]))
    assert (t["age"] >= 18).all() and t["SEQN"].is_unique


def test_splits_are_disjoint_and_complete():
    t = build_table(toy_raw(2000))
    s = stratified_split(combined_label_strata(t), 42)
    ids = {k: set(t["SEQN"][s == k]) for k in ("train", "val", "test")}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    assert sum(len(v) for v in ids.values()) == len(t)
    assert abs(len(ids["train"]) / len(t) - 0.7) < 0.02


def test_preprocessor_fit_on_train_only():
    train = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in F.FEATURE_NAMES})
    test = pd.DataFrame({c: [1000.0] for c in F.FEATURE_NAMES})
    test["sex"] = np.nan
    pre = TabularPreprocessor().fit(train)
    assert pre.mean["age"] == 2.0  # unaffected by the extreme test row
    X = pre.transform(test)
    assert X[0, pre.columns.index("sex")] == pre.fill["sex"]  # missing -> train mode
    assert X[0, pre.columns.index("age")] > 100  # standardised with TRAIN stats


def test_smoking_and_bp_mean():
    raw = toy_raw(50)
    raw.loc[0, ["SMQ020", "SMQ040"]] = [2, np.nan]
    raw.loc[1, ["SMQ020", "SMQ040"]] = [1, 3]
    raw.loc[2, ["SMQ020", "SMQ040"]] = [1, 1]
    raw.loc[3, ["BPXOSY1", "BPXOSY2", "BPXOSY3"]] = [100, np.nan, 120]
    f = build_features(raw)
    assert list(f["smoking_status"][:3]) == [0, 1, 2] and f["sbp"][3] == 110


def test_kaggle_cleaning():
    cvd = pd.DataFrame({"id": [1, 2, 3, 4], "age": [18250, 18250, 20000, 20000], "height": [170, 170, 170, 170],
                        "weight": [70, 70, 70, 70], "ap_hi": [120, 120, 16020, 100], "ap_lo": [80, 80, 80, 120],
                        "cardio": [0, 0, 1, 1]})
    out = clean_cvd(cvd)
    assert len(out) == 1 and abs(out["age"][0] - 50) < 0.1  # dup removed, impossible BP removed
    dm = pd.DataFrame({"gender": ["Male", "Male", "Other", "Female"], "age": [50] * 4, "hypertension": [0] * 4,
                       "heart_disease": [0] * 4, "smoking_history": ["never", "never", "former", "current"],
                       "bmi": [25, 25, 25, 150], "HbA1c_level": [5] * 4, "blood_glucose_level": [100] * 4,
                       "diabetes": [0] * 4})
    assert len(clean_dm(dm)) == 1  # dup, 'Other', impossible BMI removed


def test_benchmark_runner_on_synthetic(tmp_path):
    r = np.random.default_rng(0)
    x = r.normal(size=(1500, 3))
    df = pd.DataFrame(x, columns=["a", "b", "c"])
    df["y"] = (r.uniform(size=1500) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(int)
    out = run_benchmark(df, "y", ["a"], "toy", str(tmp_path))
    assert out["auroc"].iloc[0] > 0.7 and (tmp_path / "toy_metrics.csv").exists()
