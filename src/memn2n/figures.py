"""Shared look of the project figures: fixed colors, vector export."""
from pathlib import Path

import matplotlib.pyplot as plt

# Same color for a model in every figure of the project. The four colors stay
# distinct for color-blind readers.
MODEL_COLORS = {"BoW": "#eb6834", "1-hop": "#2a78d6", "2-hop": "#d55181", "3-hop": "#4a3aa7"}

# Number of added distractors: light = few, dark = many. Green, so that it is never
# confused with a model.
LEVEL_COLORS = {0: "#7cc0a4", 5: "#4a9a7b", 10: "#24735a", 20: "#0b4a38"}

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
