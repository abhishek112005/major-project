import numpy as np
import pandas as pd

from core import features, graph, labels, metrics


# ---- eGFR (hand-computed values) ----
def test_egfr_male_normal():
    # ratio = 1 -> 142 * 0.9938^50 = 104.04
    assert abs(labels.egfr_ckdepi_2021(0.9, 50, 0) - 104.04) < 0.3


def test_egfr_female():
    # k=0.7, ratio=1.4286 -> 142 * 1.4286^-1.2 * 0.9938^60 * 1.012 = 64.49
    assert abs(labels.egfr_ckdepi_2021(1.0, 60, 1) - 64.49) < 0.3


def test_egfr_low_scr_branch():
    # male Scr 0.7 -> ratio 0.7778, uses min()^-0.302 branch: 142 * 0.7778^-0.302 * 0.9938^40 = 142*1.0789*0.7798 = 119.5
    assert abs(labels.egfr_ckdepi_2021(0.7, 40, 0) - 119.5) < 0.5


# ---- labels on toy rows ----
def test_cvd_label():
    df = pd.DataFrame({"MCQ160B": [2, 2, 1, 2, 9], "MCQ160C": [2, 2, 2, 2, 2],
                       "MCQ160D": [2, 2, 2, 2, 2], "MCQ160E": [2, np.nan, 2, 2, 2],
                       "MCQ160F": [2, 2, 2, 1, 2]})
    out = labels.label_cvd(df)
    assert out[0] == 0 and np.isnan(out[1]) and out[2] == 1 and out[3] == 1 and np.isnan(out[4])


def test_dm_label_modes():
    df = pd.DataFrame({"DIQ010": [1, 2, 3, 2], "hba1c": [5, 5, 5, 7.0], "glucose": [90, 90, 90, 90]})
    d = labels.label_dm(df)
    assert d[0] == 1 and d[1] == 0 and np.isnan(d[2]) and d[3] == 0
    c = labels.label_dm(df, "composite")
    assert c[3] == 1


def test_ckd_label():
    egfr = pd.Series([90, 50, 90, np.nan, 90])
    uacr = pd.Series([10, 10, 40, 10, np.nan])
    out = labels.label_ckd(egfr, uacr)
    assert out[0] == 0 and out[1] == 1 and out[2] == 1
    assert np.isnan(out[3]) and np.isnan(out[4])


# ---- metrics ----
def test_ece_perfectly_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert metrics.ece(y, p) < 0.01


def test_ece_miscalibrated():
    assert metrics.ece(np.zeros(100), np.full(100, 0.9)) > 0.85


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1, 50000)
    y = (rng.uniform(size=z.size) < metrics.sigmoid(z)).astype(int)
    T = metrics.fit_temperature(y, z * 3)  # logits inflated 3x -> T ~ 3
    assert 2.6 < T < 3.4


def test_hosmer_lemeshow_dof_pvalue():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, 5000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    stat, pv = metrics.hosmer_lemeshow(y, p)
    assert stat >= 0 and 0 <= pv <= 1


# ---- graph ----
def test_adjacency_shapes_and_edges():
    assert graph.NODES == ["CVD", "DM", "CKD"]
    P = graph.pathway_adjacency()
    assert P.shape == (3, 3) and P.sum() == 4
    assert P[graph.IDX["DM"], graph.IDX["CKD"]] == 1
    assert P[graph.IDX["CKD"], graph.IDX["DM"]] == 0
    assert graph.self_only_adjacency().sum() == 0
    F = graph.full_adjacency()
    assert F.sum() == 6 and (F == F.T).all() and np.trace(F) == 0


def test_random_adjacency_same_edge_count_and_varies():
    mats = [graph.random_adjacency(s) for s in range(10)]
    assert all(m.sum() == 4 and np.trace(m) == 0 for m in mats)
    assert len({m.tobytes() for m in mats}) > 1


def test_mean_aggregation_rows():
    alpha = graph.mean_aggregation_weights(graph.pathway_adjacency())
    # CVD (index 0) receives from DM and CKD -> each 0.5; DM receives nothing
    assert alpha[:, graph.IDX["CVD"]].sum() == 1.0
    assert alpha[:, graph.IDX["DM"]].sum() == 0.0


# ---- features / leakage ----
def test_no_forbidden_feature():
    assert not (set(features.FEATURE_NAMES) & features.FORBIDDEN_INPUTS)


def test_composite_dm_drops_glycaemic():
    names = features.features_for("dm", "composite")
    assert "hba1c" not in names and "glucose" not in names
    assert "hba1c" in features.features_for("dm", "diagnosed_only")
    assert "hba1c" in features.features_for("cvd", "composite")


def test_temperature_bias_fixes_prior_shift():
    # Logits shifted upward by +2 (like class-weighted training): bias must come out near -2, T near 1
    rng = np.random.default_rng(3)
    z = rng.normal(0, 1, 60000)
    y = (rng.uniform(size=z.size) < metrics.sigmoid(z)).astype(int)
    T, b = metrics.fit_temperature_bias(y, z + 2)
    assert 0.85 < T < 1.15 and -2.2 < b < -1.8
    fns, _ = metrics.calibration_variants(y, z + 2)
    ece = {k: metrics.ece(y, f(z + 2)) for k, f in fns.items()}
    assert ece["temperature_bias"] < 0.02 < ece["temperature"]
    assert set(fns) == {"uncalibrated", "temperature", "temperature_bias"}
