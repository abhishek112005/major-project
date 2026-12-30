"""Test AUROC by variant and disease, for both pairing modes.

Input : results/eval_per_seed.csv (one value per training seed)
Output: figures/fig01_auroc_by_variant.png and figures/data/fig01_auroc_by_variant.csv

Bars are the mean over 5 seeds, error bars the standard deviation, dots the
individual runs.
"""
import pandas as pd

from _style import (COLORS, DATA, DOUBLE_COLUMN, RESULTS, apply_style, plt, save)

NAME = "fig01_auroc_by_variant"
DISEASES = ["CVD", "DM", "CKD"]
PAIRINGS = {"dm_conditioned": "DM-conditioned", "random": "random"}
SHORT = {
    "V0a_clinical_only": "Clinical only",
    "V0b_image_only": "Image only",
    "V1_mlp": "MLP",
    "V2_gnn_self": "GNN self",
    "V3_gnn_random": "GNN random",
    "V4_gnn_full": "GNN full",
    "V5_gnn_pathway": "GNN pathway",
}


def load():
    table = pd.read_csv(RESULTS / "eval_per_seed.csv")
    # AUROC is the same for every calibration method, so keep one set of rows.
    table = table[table.calibration == "uncalibrated"]
    table = table[["pairing", "disease", "variant", "seed", "auroc"]]
    assert len(table) == len(PAIRINGS) * len(DISEASES) * len(COLORS) * 5
    return table


def draw_panel(ax, table):
    for x, variant in enumerate(COLORS):
        runs = table[table.variant == variant].auroc
        ax.bar(x, runs.mean(), 0.8, color=COLORS[variant], edgecolor="black", linewidth=0.6,
               yerr=runs.std(), capsize=2, error_kw={"elinewidth": 0.8, "capthick": 0.8})
        ax.plot([x] * len(runs), runs, "o", color="black", markersize=1.8, zorder=3)
        dark = variant not in ("V0b_image_only", "V2_gnn_self")
        ax.text(x, 0.04, f"{runs.mean():.3f}", rotation=90, ha="center", va="bottom",
                fontsize=7.5, color="white" if dark else "black")
    ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--")  # chance level
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(len(COLORS)), [SHORT[v] for v in COLORS], rotation=45, ha="right",
                  rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)


def main():
    apply_style()
    table = load()
    table.to_csv(DATA / f"{NAME}.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COLUMN, 4.8), sharex=True, sharey=True,
                             layout="constrained")
    for row, (pairing, title) in enumerate(PAIRINGS.items()):
        for col, disease in enumerate(DISEASES):
            ax = axes[row, col]
            draw_panel(ax, table[(table.pairing == pairing) & (table.disease == disease)])
            ax.set_title(f"{disease}, {title} pairing")
        axes[row, 0].set_ylabel("Test ROC-AUC")
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
