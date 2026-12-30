"""Diagram of the whole prediction pipeline (served model: V5, pathway GNN).

Follows core/models.py, core/fusion.py, core/graph.py and backend/app/predict.py.
It holds no measured results, so the CSV lists the diagram's components.
Output: figures/fig08_architecture.png and figures/data/fig08_architecture.csv
"""
import sys

import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from _style import COLORS, DATA, DOUBLE_COLUMN, ROOT, apply_style, plt, save

sys.path.insert(0, str(ROOT))
from core.features import FEATURE_NAMES  # noqa: E402
from core.fusion import clinical_columns  # noqa: E402
from core.graph import NODES, PATHWAY_EDGES  # noqa: E402
from core.models import IMAGE_EMB_DIM  # noqa: E402

NAME = "fig08_architecture"
WIDTH, HEIGHT = DOUBLE_COLUMN, 3.5  # drawing units are inches

PLAIN = ("#F2F2F2", "#555555")   # fill, edge
GRAPH = ("#F1EAF6", COLORS["V5_gnn_pathway"])
EXTRA = ("white", "#777777")     # explanation outputs (dashed)
CLINICAL = ("#DCEAF6", "#1F77B4")
IMAGE = ("#FFEAD5", "#FF7F0E")
OUTPUT = ("#E0F1E0", "#2CA02C")

components = []  # filled by box(), saved as the CSV


def box(ax, name, x, y, w, h, text, style=PLAIN, dashed=False):
    """Rounded box with its lower-left corner at (x, y). Returns its geometry."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=style[0], edgecolor=style[1], linewidth=0.9,
                                linestyle="--" if dashed else "-"))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8,
                linespacing=1.25)
    components.append({"component": name, "label": " ".join(text.split())})
    return x, y, w, h


def arrow(ax, start, end, dashed=False, color="#333333"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.9, color=color, shrinkA=0, shrinkB=0,
                                 linestyle="--" if dashed else "-"))


def draw_graph(ax, cx, cy):
    """The three disease nodes and the four pathway edges."""
    positions = {"DM": (cx, cy + 0.34), "CVD": (cx - 0.34, cy - 0.24),
                 "CKD": (cx + 0.34, cy - 0.24)}
    radius = 0.17
    for source, target in PATHWAY_EDGES:
        both_ways = (target, source) in PATHWAY_EDGES
        ax.add_patch(FancyArrowPatch(
            positions[source], positions[target], arrowstyle="-|>", mutation_scale=8,
            linewidth=0.9, color=GRAPH[1], shrinkA=radius * 72, shrinkB=radius * 72,
            connectionstyle=f"arc3,rad={0.25 if both_ways else 0}"))
    for node in NODES:
        ax.add_patch(Circle(positions[node], radius, facecolor="white",
                            edgecolor=GRAPH[1], linewidth=0.9, zorder=3))
        ax.text(*positions[node], node, ha="center", va="center", fontsize=8, zorder=4)


def draw(ax):
    n_features, n_clinical = len(FEATURE_NAMES), len(clinical_columns())

    # Clinical branch (top row)
    box(ax, "clinical input", 0.02, 2.25, 0.98, 0.66,
        f"Clinical data\n{n_features} features\n(NHANES)", style=CLINICAL)
    box(ax, "XGBoost models", 1.25, 2.25, 0.98, 0.66, "XGBoost\nCVD, DM, CKD\n3 logits", style=CLINICAL)
    box(ax, "clinical projection", 2.48, 2.25, 0.92, 0.66, f"Linear\n{n_clinical} \u2192 64", style=CLINICAL)
    arrow(ax, (1.00, 2.58), (1.25, 2.58))
    arrow(ax, (2.23, 2.58), (2.48, 2.58))
    # The standardised features skip the XGBoost models.
    ax.plot([0.51, 0.51, 2.94], [2.91, 3.17, 3.17], color="#333333", linewidth=0.9)
    arrow(ax, (2.94, 3.17), (2.94, 2.91))
    ax.text(1.72, 3.21, f"{n_features} standardised features", ha="center", va="bottom", fontsize=8)

    # Image branch (bottom row)
    box(ax, "retinal image input", 0.02, 0.95, 0.98, 0.66,
        "Retinal image\n224 \u00d7 224\n(APTOS)", style=IMAGE)
    box(ax, "image encoder", 1.25, 0.95, 0.98, 0.66,
        f"EfficientNet-B0\n{IMAGE_EMB_DIM}-d\nembedding", style=IMAGE)
    box(ax, "image projection", 2.48, 0.95, 0.92, 0.66, f"Linear\n{IMAGE_EMB_DIM} \u2192 64", style=IMAGE)
    arrow(ax, (1.00, 1.28), (1.25, 1.28))
    arrow(ax, (2.23, 1.28), (2.48, 1.28))
    ax.text(2.94, 0.91, "placeholder if\nno image", ha="center", va="top", fontsize=8,
            color="#444444", linespacing=1.2)

    # The two inputs come from different people.
    ax.plot([0.51, 0.51], [1.61, 2.25], color="#333333", linewidth=0.9, linestyle=":")
    ax.text(0.58, 1.93, "simulated\npairing", ha="left", va="center", fontsize=8,
            style="italic", linespacing=1.2)

    # Fusion
    box(ax, "fusion layer", 3.62, 1.55, 0.82, 0.76, "Concatenate\nLinear, ReLU\n128 \u2192 64")
    arrow(ax, (3.40, 2.58), (3.82, 2.31))
    arrow(ax, (3.40, 1.28), (3.82, 1.55))

    # Graph network
    box(ax, "graph network", 4.68, 1.02, 1.20, 1.82, "", style=GRAPH)
    components[-1]["label"] = "Node init per disease, 2 message-passing layers on pathway graph"
    ax.text(5.28, 2.64, "Disease GNN", ha="center", va="center", fontsize=8, fontweight="bold")
    draw_graph(ax, 5.28, 1.93)
    ax.text(5.28, 1.27, "node per disease\n2 layers", ha="center", va="center", fontsize=8,
            linespacing=1.2)
    arrow(ax, (4.44, 1.93), (4.68, 1.93))

    # Output
    box(ax, "calibration and output", 6.10, 1.45, 0.88, 0.96,
        "Temperature\n+ bias\n\nCVD, DM,\nCKD risk", style=OUTPUT)
    arrow(ax, (5.88, 1.93), (6.10, 1.93))

    # Explanation outputs
    for name, x, w, text, source_x, source_y in [
        ("SHAP", 1.25, 0.98, "SHAP values", 1.74, 2.25),
        ("DR grade and Grad-CAM", 1.25, 0.98, "DR grade,\nGrad-CAM", 1.74, 0.95),
        ("edge influence", 4.68, 1.20, "Edge influence", 5.28, 1.02),
    ]:
        top = source_y - 0.18
        height = 0.40 if "\n" in text else 0.34
        box(ax, name, x, top - height, w, height, text, style=EXTRA, dashed=True)
        arrow(ax, (source_x, source_y), (source_x, top), dashed=True, color=EXTRA[1])


def main():
    apply_style()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_axis_off()
    draw(ax)
    pd.DataFrame(components).to_csv(DATA / f"{NAME}.csv", index=False)
    print(save(fig, NAME))


if __name__ == "__main__":
    main()
