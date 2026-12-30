"""Test reliability curves before and after temperature + bias calibration.

Input : results/preds/*.npz (saved logits) and results/ablation_table.csv (check)
Output: figures/fig03_reliability.png and figures/data/fig03_reliability.csv

Calibration is fitted per seed on the labelled validation samples with the
functions in core/metrics.py. The test predictions of the 5 seeds are then
pooled and grouped into 10 equal-width bins. Hollow points are bins holding
fewer than 10 test people per seed on average.
"""
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from _style import (COLORS, DATA, DOUBLE_COLUMN, LABELS, RESULTS, ROOT,
                    apply_style, plt, save)

sys.path.insert(0, str(ROOT))
from core.metrics import calibration_variants, ece, reliability_curve  # noqa: E402

NAME = "fig03_reliability"
PAIRING = "dm_conditioned"
DISEASES = ["CVD", "DM", "CKD"]  # column order in the saved predictions
SEEDS = [42, 43, 44, 45, 46]
VARIANTS = {"V0a_clinical_only": "o", "V1_mlp": "s", "V5_gnn_pathway": "^"}
STAGES = {"uncalibrated": "Uncalibrated", "temperature_bias": "Temperature + bias"}
FEW = 10  # people per seed


def predictions(variant, k, saved):
    """Pooled test labels and probabilities over seeds, for both stages."""
    labels, probs = [], {stage: [] for stage in STAGES}
    eces = {stage: [] for stage in STAGES}
    for seed in SEEDS:
        d = np.load(RESULTS / "preds" / f"{PAIRING}__{variant}__seed{seed}.npz")
        val = ~np.isnan(d["val_y"][:, k])
        test = ~np.isnan(d["test_y"][:, k])
        fns, _ = calibration_variants(d["val_y"][val, k].astype(int), d["val_logits"][val, k])
        y = d["test_y"][test, k].astype(int)
        labels.append(y)
        for stage in STAGES:
            p = fns[stage](d["test_logits"][test, k])
            probs[stage].append(p)
            eces[stage].append(ece(y, p))
    # The recomputed ECE must equal the value in the results table.
    for stage in STAGES:
        row = saved[(saved.pairing == PAIRING) & (saved.variant == variant)
                    & (saved.disease == DISEASES[k]) & (saved.calibration == stage)]
        assert abs(row.ece_mean.iloc[0] - np.mean(eces[stage])) < 1e-4, (variant, stage)
    return np.concatenate(labels), {s: np.concatenate(p) for s, p in probs.items()}


def build_table():
    saved = pd.read_csv(RESULTS / "ablation_table.csv")
    rows = []
    for k, disease in enumerate(DISEASES):
        for variant in VARIANTS:
            y, probs = predictions(variant, k, saved)
            for stage, p in probs.items():
                for predicted, observed, count in reliability_curve(y, p):
                    rows.append({"disease": disease, "variant": variant,
                                 "calibration": stage, "mean_predicted": predicted,
                                 "observed_fraction": observed,
                                 "people_per_seed": count / len(SEEDS)})
    return pd.DataFrame(rows)


def draw_panel(ax, table):
    ax.plot([0, 1], [0, 1], color="#888888", linewidth=0.8, linestyle=":")
    for variant, marker in VARIANTS.items():
        d = table[table.variant == variant]
        color = COLORS[variant]
        ax.plot(d.mean_predicted, d.observed_fraction, color=color, linewidth=1.2)
        enough = d.people_per_seed >= FEW
        for mask, face in ((enough, color), (~enough, "white")):
            ax.plot(d.mean_predicted[mask], d.observed_fraction[mask], linestyle="none",
                    marker=marker, markersize=4, color=color, markerfacecolor=face)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_aspect("equal")


def main():
    apply_style()
    table = build_table()
    table.to_csv(DATA / f"{NAME}.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COLUMN, 4.9), sharex=True,
                             sharey=True, layout="constrained")
    for row, (stage, stage_name) in enumerate(STAGES.items()):
        for col, disease in enumerate(DISEASES):
            ax = axes[row, col]
            draw_panel(ax, table[(table.disease == disease) & (table.calibration == stage)])
            ax.set_title(f"{disease}, {stage_name.lower()}")
    axes[1, 1].set_xlabel("Mean predicted risk")
    fig.supylabel("Observed fraction positive", fontsize=8)

    handles = [Line2D([], [], color=COLORS[v], marker=m, markersize=4, label=LABELS[v])
               for v, m in VARIANTS.items()]
    handles.append(Line2D([], [], color="#888888", linestyle=":", label="Perfect"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
