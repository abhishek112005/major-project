"""Paired test AUROC differences (A minus B) with bootstrap 95% CIs.

Input : results/comparisons.csv and results/comparisons_v5_v0a.csv
Output: figures/fig02_auroc_differences.png and figures/data/fig02_auroc_differences.csv

Each row is coloured by variant A. Rows marked with a dagger were added after
the original set of comparisons.
"""
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from _style import (COLORS, DATA, DOUBLE_COLUMN, RESULTS, apply_style, plt, save)

NAME = "fig02_auroc_differences"
DISEASES = ["CVD", "DM", "CKD"]
# (A, B, row label), from top to bottom
ROWS = [
    ("V1_mlp", "V0a_clinical_only", "V1 \u2212 V0a"),
    ("V5_gnn_pathway", "V0a_clinical_only", "V5 \u2212 V0a \u2020"),
    ("V2_gnn_self", "V1_mlp", "V2 \u2212 V1"),
    ("V5_gnn_pathway", "V1_mlp", "V5 \u2212 V1"),
    ("V5_gnn_pathway", "V2_gnn_self", "V5 \u2212 V2"),
    ("V5_gnn_pathway", "V3_gnn_random", "V5 \u2212 V3"),
    ("V5_gnn_pathway", "V4_gnn_full", "V5 \u2212 V4"),
]
# pairing -> (legend text, filled marker?, vertical offset within a row)
PAIRINGS = {
    "dm_conditioned": ("DM-conditioned pairing", True, -0.17),
    "random": ("Random pairing", False, 0.17),
}


def load():
    table = pd.concat([pd.read_csv(RESULTS / "comparisons.csv"),
                       pd.read_csv(RESULTS / "comparisons_v5_v0a.csv")],
                      ignore_index=True)
    assert len(table) == len(ROWS) * len(DISEASES) * len(PAIRINGS)
    assert not table.duplicated(["pairing", "disease", "A", "B"]).any()
    return table


def draw_panel(ax, table, disease):
    for row, (a, b, _) in enumerate(ROWS):
        for pairing, (_, filled, offset) in PAIRINGS.items():
            r = table[(table.disease == disease) & (table.pairing == pairing)
                      & (table.A == a) & (table.B == b)].iloc[0]
            diff = r.auroc_diff_A_minus_B
            color = COLORS[a]
            ax.errorbar(diff, row + offset,
                        xerr=[[diff - r.ci_low], [r.ci_high - diff]], fmt="o",
                        markersize=4, color=color, markeredgewidth=1.1,
                        markerfacecolor=color if filled else "white",
                        elinewidth=1.1, capsize=2)
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.axhline(1.5, color="#BBBBBB", linewidth=0.6, linestyle="--")  # row groups
    ax.set_title(disease)
    ax.set_xlim(-0.05, 0.05)
    ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: "0" if x == 0 else f"{x:+.2f}".replace("-", "\u2212")))
    ax.set_xlabel("AUROC difference")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def main():
    apply_style()
    table = load()
    table.to_csv(DATA / f"{NAME}.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN, 3.2), sharey=True)
    for ax, disease in zip(axes, DISEASES):
        draw_panel(ax, table, disease)
    axes[0].set_yticks(range(len(ROWS)), [label for _, _, label in ROWS])
    axes[0].set_ylim(len(ROWS) - 0.5, -0.5)  # first row at the top

    handles = [Line2D([], [], linestyle="none", marker="o", markersize=4,
                      color="black", markerfacecolor="black" if filled else "white",
                      label=text)
               for text, filled, _ in PAIRINGS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.54, -0.06))
    fig.tight_layout(w_pad=1.0)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
