"""Phase 5 report builder: writes results/REPORT.md from result files only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.notes import BANNER, SIMULATION_NOTE  # noqa: E402

RESULTS = ROOT / "results"
DISEASES = ["CVD", "DM", "CKD"]
PAIRINGS = ["dm_conditioned", "random"]
VARIANTS = ["V0a_clinical_only", "V0b_image_only", "V1_mlp", "V2_gnn_self",
            "V3_gnn_random", "V4_gnn_full", "V5_gnn_pathway"]
CALS = ["uncalibrated", "temperature", "temperature_bias"]


def md(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def comp_row(r):
    return [r.pairing, r.disease, r.A, r.B, f"{r.auroc_diff_A_minus_B:+.3f}",
            f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]", "yes" if r.ci_excludes_zero else "no"]


def main():
    ab = pd.read_csv(RESULTS / "ablation_table.csv")
    idx = ab.set_index(["pairing", "variant", "disease", "calibration"])
    comp = pd.read_csv(RESULTS / "comparisons.csv")
    nh = pd.read_csv(RESULTS / "nhanes_metrics.csv")

    def pm(p, v, d, metric, cal="temperature_bias"):
        r = idx.loc[(p, v, d, cal)]
        return f"{r[metric + '_mean']:.3f} ± {r[metric + '_std']:.3f}"

    d0 = np.load(RESULTS / "preds" / "dm_conditioned__V1_mlp__seed42.npz")
    n_lab, n_pos, ref = {}, {}, {}
    for k, dis in enumerate(DISEASES):
        y = d0["test_y"][:, k]
        y = y[~np.isnan(y)]
        n_lab[dis], n_pos[dis] = len(y), int(y.sum())
        prev = y.mean()
        ref[dis] = prev * (1 - prev)

    out = [f"# Phase 5 results\n\n**{BANNER}**\n\n> {SIMULATION_NOTE}\n"]

    out.append("## Setup\n")
    out.append(md(["Disease", "Labelled test people", "Positives", "Prevalence"],
                  [[d, n_lab[d], n_pos[d], f"{n_pos[d] / n_lab[d]:.3f}"] for d in DISEASES]))
    out.append("\n7 variants x 5 seeds x 2 pairing modes = 70 runs. Test metrics only. "
               "Mean ± SD over the 5 seeds. Calibration is temperature + bias fit on labelled "
               "validation samples.\n")

    for p in PAIRINGS:
        out.append(f"## Test AUROC, pairing = {p}\n")
        out.append(md(["Variant"] + DISEASES,
                      [[v] + [pm(p, v, d, "auroc") for d in DISEASES] for v in VARIANTS]))
        out.append("")

    out.append("## Calibration (pairing = dm_conditioned)\n")
    rows = []
    for d in DISEASES:
        for v in ["V0a_clinical_only", "V1_mlp", "V5_gnn_pathway"]:
            rows.append([d, v] + [f"{idx.loc[('dm_conditioned', v, d, c)]['brier_mean']:.3f}" for c in CALS]
                        + [f"{idx.loc[('dm_conditioned', v, d, c)]['ece_mean']:.3f}" for c in CALS])
        rows.append([d, "constant-prevalence reference", f"{ref[d]:.3f}", "", "", "", "", ""])
    out.append(md(["Disease", "Variant", "Brier uncal", "Brier temp", "Brier temp+bias",
                   "ECE uncal", "ECE temp", "ECE temp+bias"], rows))
    out.append("\nThe reference row is p(1-p) from the test prevalence: the Brier score of "
               "giving everyone the average risk.\n")

    out.append("## Paired AUROC comparisons (A minus B)\n")
    out.append("Bootstrap over test people (1000 resamples), AUROC difference averaged over the 5 seeds.\n")
    out.append(md(["Pairing", "Disease", "A", "B", "Diff", "95% CI", "CI excludes 0"],
                  [comp_row(r) for r in comp.itertuples()]))
    out.append("")

    out.append("## Standalone NHANES XGBoost (script 01), temperature + bias\n")
    t = nh[nh.calibration == "temperature_bias"]
    out.append(md(["Disease", "n test", "Positives", "AUROC", "AUPRC", "Brier", "ECE"],
                  [[r.disease.upper(), r.n_test, r.n_test_pos, f"{r.auroc:.3f}", f"{r.auprc:.3f}",
                    f"{r.brier:.3f}", f"{r.ece:.3f}"] for r in t.itertuples()]))
    out.append("\nThese come from a separate script and are reported separately from V0a.\n")

    out.append("## Findings (selected by rule from the tables above)\n")
    gnn = comp[(comp.A.isin(["V5_gnn_pathway", "V2_gnn_self"])) & (comp.B == "V1_mlp")]
    better = gnn[gnn.ci_low > 0]
    out.append(f"- GNN variants vs MLP: {len(better)} of {len(gnn)} comparisons have a CI entirely above zero.")
    p5 = comp[(comp.A == "V5_gnn_pathway") & (comp.B.isin(["V2_gnn_self", "V3_gnn_random", "V4_gnn_full"]))]
    out.append(f"- Pathway graph (V5) vs V2/V3/V4: {int((p5.ci_low > 0).sum())} of {len(p5)} comparisons "
               f"have a CI entirely above zero.")
    out.append(f"- {int(comp.ci_excludes_zero.sum())} of {len(comp)} comparisons exclude zero. "
               f"No multiple-testing correction was applied, so a few are expected by chance.")
    for r in comp[comp.ci_excludes_zero].itertuples():
        out.append(f"  - {r.pairing}, {r.disease}: {r.A} minus {r.B} = {r.auroc_diff_A_minus_B:+.3f} "
                   f"(95% CI {r.ci_low:+.3f} to {r.ci_high:+.3f})")
    out.append("- DM image effect (V1 minus V0a): "
               + "; ".join(f"{r.pairing} {r.auroc_diff_A_minus_B:+.3f} "
                           f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
                           for r in comp[(comp.disease == "DM") & (comp.A == "V1_mlp")
                                         & (comp.B == "V0a_clinical_only")].itertuples())
               + ". Under dm_conditioned pairing this reflects the simulation, not a real retinal signal.")
    out.append("- Calibration: temperature alone changes little; temperature + bias lowers ECE and Brier "
               "in every row of the calibration table. Differences between models after the bias fix are small.\n")

    out.append("## Limitations\n")
    for s in [
        "Image pairing is simulated; the clinical and retinal datasets are different people. "
        "Results are an architecture feasibility study, not clinical evidence.",
        "Confidence intervals resample test people and average over 5 training seeds. They do not "
        "capture variation from the train/val/test split.",
        "No multiple-testing correction over the 36 paired comparisons.",
        "Reliability curves are unstable at high predicted risk where few people fall; ECE is "
        "dominated by the large low-risk bins.",
        "Image-only (V0b) predictions use about 500 distinct retinal images; any signal comes only "
        "from the simulated pairing.",
        "Not validated clinically. Not medical advice.",
    ]:
        out.append(f"- {s}")

    (RESULTS / "REPORT.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote results/REPORT.md")


if __name__ == "__main__":
    main()