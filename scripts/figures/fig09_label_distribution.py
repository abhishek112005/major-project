"""NHANES label counts and test-split sizes per disease.

Input : results/nhanes_label_counts.csv,
        data/processed/nhanes_clinical_inputs.csv (split and labels) and
        results/preds (cross-check of the test counts)
Output: figures/fig09_label_distribution.png and figures/data/fig09_label_distribution.csv
"""
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from _style import DATA, RESULTS, ROOT, SINGLE_COLUMN, apply_style, plt, save

NAME = "fig09_label_distribution"
DISEASES = ["cvd", "dm", "ckd"]  # column order in the saved predictions
POSITIVE, NEGATIVE, MISSING = "#D62728", "#2CA02C", "#D0D0D0"
TEXT_SIZE = 8


def load():
    counts = pd.read_csv(RESULTS / "nhanes_label_counts.csv").set_index("disease")
    people = pd.read_csv(ROOT / "data" / "processed" / "nhanes_clinical_inputs.csv")
    test = people[people.split == "test"]
    preds = np.load(RESULTS / "preds" / "dm_conditioned__V1_mlp__seed42.npz")["test_y"]

    rows = []
    for k, d in enumerate(DISEASES):
        c = counts.loc[d]
        n_test, n_pos = int(test[d].notna().sum()), int((test[d] == 1).sum())
        # The split file and the saved predictions must agree.
        assert n_test == (~np.isnan(preds[:, k])).sum() and n_pos == np.nansum(preds[:, k])
        assert c.n_pos + c.n_neg + c.n_missing == c.n_total
        rows.append({"disease": d.upper(), "positive": int(c.n_pos), "negative": int(c.n_neg),
                     "missing": int(c.n_missing), "test_n": n_test, "test_positive": n_pos,
                     "test_positive_percent": 100 * n_pos / n_test})
    return pd.DataFrame(rows)


def vertical_count(ax, x, height, value, inside):
    """Write a count along a bar: inside tall bars, above short ones."""
    ax.annotate(str(value), (x, height), xytext=(0, -3 if inside else 3),
                textcoords="offset points", rotation=90, ha="center",
                va="top" if inside else "bottom", fontsize=TEXT_SIZE,
                color="black")


def bars(ax, table, series, width, limit):
    """Grouped bars; series = [(column, colour)]."""
    x = np.arange(len(table))
    for i, (column, color) in enumerate(series):
        positions = x + (i - (len(series) - 1) / 2) * width
        ax.bar(positions, table[column], width, color=color, edgecolor="black", linewidth=0.6)
        for xi, value in zip(positions, table[column]):
            inside = value > 0.45 * limit  # only the light bars are this tall
            vertical_count(ax, xi, value, value, inside)
    ax.set_xticks(x, table.disease)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, limit)


def main():
    apply_style()
    table = load()
    table.to_csv(DATA / f"{NAME}.csv", index=False)
    print(table.to_string(index=False))

    fig, (left, right) = plt.subplots(1, 2, figsize=(SINGLE_COLUMN, 2.4), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.35, 1]})
    bars(left, table, [("positive", POSITIVE), ("negative", NEGATIVE), ("missing", MISSING)],
         width=0.29, limit=8800)
    left.set_title("All adults")
    left.set_ylabel("People")

    bars(right, table, [("test_n", "#1F77B4"), ("test_positive", POSITIVE)],
         width=0.4, limit=1700)
    right.set_title("Test split")
    for i, row in table.iterrows():
        right.text(i, row.test_n + 40, f"{row.test_positive_percent:.1f}%",
                   ha="center", va="bottom", fontsize=7)

    handles = [Patch(color=POSITIVE, label="Positive"), Patch(color=NEGATIVE, label="Negative"),
               Patch(color="#1F77B4", label="All test"),
               Patch(color=MISSING, label="Missing")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False,
               handlelength=1, columnspacing=1)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
