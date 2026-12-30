"""Shared plot style so that every figure looks the same."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = FIGURES / "data"

SINGLE_COLUMN = 3.4  # width in inches
DOUBLE_COLUMN = 7.0

# One colour per variant, identical in every figure.
COLORS = {
    "V0a_clinical_only": "#9E9E9E",  # grey
    "V0b_image_only": "#D0D0D0",     # light grey
    "V1_mlp": "#1F77B4",             # blue
    "V2_gnn_self": "#FF7F0E",        # orange
    "V3_gnn_random": "#2CA02C",      # green
    "V4_gnn_full": "#D62728",        # red (vermillion)
    "V5_gnn_pathway": "#9467BD",     # purple
}

# V0a and V0b use the pathway GNN with one input switched off (see core/fusion.py).
LABELS = {
    "V0a_clinical_only": "V0a clinical only",
    "V0b_image_only": "V0b image only",
    "V1_mlp": "V1 MLP",
    "V2_gnn_self": "V2 GNN, self only",
    "V3_gnn_random": "V3 GNN, random graph",
    "V4_gnn_full": "V4 GNN, full graph",
    "V5_gnn_pathway": "V5 GNN, pathway graph",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save(fig, name):
    """Save as a 300 dpi PNG with no software tag in the metadata."""
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return path
