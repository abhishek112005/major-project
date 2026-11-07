"""Every table number in REPORT.md must match the result files."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REPORT = (RES / "REPORT.md").read_text(encoding="utf-8")


def test_banner_present():
    from core.notes import BANNER, SIMULATION_NOTE
    assert BANNER in REPORT and SIMULATION_NOTE in REPORT


def test_auroc_cells_match_ablation():
    ab = pd.read_csv(RES / "ablation_table.csv")
    ab = ab[ab.calibration == "temperature_bias"]
    for r in ab.itertuples():
        assert f"{r.auroc_mean:.3f} ± {r.auroc_std:.3f}" in REPORT, (r.pairing, r.variant, r.disease)


def test_comparison_rows_match():
    comp = pd.read_csv(RES / "comparisons.csv")
    for r in comp.itertuples():
        row = (f"| {r.pairing} | {r.disease} | {r.A} | {r.B} | {r.auroc_diff_A_minus_B:+.3f} | "
               f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {'yes' if r.ci_excludes_zero else 'no'} |")
        assert row in REPORT, row


def test_calibration_cells_match():
    ab = pd.read_csv(RES / "ablation_table.csv")
    sub = ab[(ab.pairing == "dm_conditioned")
             & ab.variant.isin(["V0a_clinical_only", "V1_mlp", "V5_gnn_pathway"])]
    for r in sub.itertuples():
        assert f"{r.brier_mean:.3f}" in REPORT and f"{r.ece_mean:.3f}" in REPORT


def test_nhanes_rows_match():
    nh = pd.read_csv(RES / "nhanes_metrics.csv")
    for r in nh[nh.calibration == "temperature_bias"].itertuples():
        assert f"| {r.disease.upper()} | {r.n_test} | {r.n_test_pos} | {r.auroc:.3f} |" in REPORT


def test_no_placeholder_text():
    assert "TODO" not in REPORT and "nan" not in REPORT.lower().replace("nanes", "")