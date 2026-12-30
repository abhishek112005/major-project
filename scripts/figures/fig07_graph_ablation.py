"""Test AUROC of the GNN with four graph structures (V2 to V5).

Input : results/ablation_table.csv (mean and SD over 5 training seeds)
Output: figures/fig07_graph_ablation.png and figures/data/fig07_graph_ablation.csv

Rows are diseases and columns are pairing modes. Every panel covers the same
AUROC range (0.024), so vertical differences can be compared between panels.
The dashed line is the V1 MLP mean, for reference.
"""
import pandas as pd
from matplotlib.ticker import MultipleLocator

from _style import (COLORS, DATA, RESULTS, SINGLE_COLUMN, apply_style, plt, save)

NAME = "fig07_graph_ablation"
DISEASES = ["CVD", "DM", "CKD"]
PAIRINGS = {"dm_conditioned": "DM-conditioned", "random": "random"}
# variant -> x-axis label
GRAPHS = {
    "V2_gnn_self": "Self only",
    "V3_gnn_random": "Random",
    "V4_gnn_full": "Full",
    "V5_gnn_pathway": "Pathway",
}
REFERENCE = "V1_mlp"
HALF_RANGE = 0.012


def load():
    table = pd.read_csv(RESULTS / "ablation_table.csv")
    # AUROC is the same for every calibration method, so keep one set of rows.
    table = table[(table.calibration == "uncalibrated")
                  & table.variant.isin([REFERENCE, *GRAPHS])]
    table = table[["pairing", "disease", "variant", "auroc_mean", "auroc_std"]]
    assert len(table) == len(PAIRINGS) * len(DISEASES) * (len(GRAPHS) + 1)
    return table


def draw_panel(ax, values):
    values = values.set_index("variant")
    low = values.auroc_mean - values.auroc_std
    high = values.auroc_mean + values.auroc_std
    centre = round((low.min() + high.max()) / 2, 3)
    assert low.min() >= centre - HALF_RANGE and high.max() <= centre + HALF_RANGE

    ax.axhline(values.auroc_mean[REFERENCE], color=COLORS[REFERENCE], linewidth=1,
               linestyle="--", label="V1 MLP")
    for x, variant in enumerate(GRAPHS):
        ax.errorbar(x, values.auroc_mean[variant], yerr=values.auroc_std[variant],
                    fmt="o", markersize=5, color=COLORS[variant], elinewidth=1.1,
                    capsize=2)
    ax.set_ylim(centre - HALF_RANGE, centre + HALF_RANGE)
    ax.yaxis.set_major_locator(MultipleLocator(0.01))
    ax.yaxis.set_major_formatter("{x:.2f}")
    ax.set_xlim(-0.5, len(GRAPHS) - 0.5)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    apply_style()
    table = load()
    table.to_csv(DATA / f"{NAME}.csv", index=False)

    fig, axes = plt.subplots(3, 2, figsize=(SINGLE_COLUMN, 4.4), sharex=True,
                             layout="constrained")
    for row, disease in enumerate(DISEASES):
        for col, (pairing, title) in enumerate(PAIRINGS.items()):
            ax = axes[row, col]
            draw_panel(ax, table[(table.disease == disease) & (table.pairing == pairing)])
            ax.set_title(f"{disease}, {title}")
    for ax in axes[-1]:
        ax.set_xticks(range(len(GRAPHS)), GRAPHS.values(), rotation=45, ha="right",
                      rotation_mode="anchor")
    fig.supylabel("Test AUROC", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
