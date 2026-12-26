"""Shared look of the project figures: one fixed color per model, vector export."""
from pathlib import Path

import matplotlib.pyplot as plt

# Same color for a model in every figure of the project. The three colors stay
# distinct for color-blind readers.
MODEL_COLORS = {"BoW": "#eb6834", "1-hop": "#2a78d6", "3-hop": "#4a3aa7"}

EXPERIMENTAL_DIR = Path(__file__).resolve().parents[2] / "outputs/figures"


def set_style():
    """Readable text, light grid and no useless frame."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e4e4e4",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.hashsalt": "memn2n",
    })


def save_figure(fig, name, folder=EXPERIMENTAL_DIR):
    """Save a figure as vector SVG and PDF."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    print("saved:", f"{name}.svg", f"{name}.pdf")
