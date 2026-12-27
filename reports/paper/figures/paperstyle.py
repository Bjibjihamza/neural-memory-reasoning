"""Look of the paper figures. The rules are explained in DESIGN_SYSTEM.md.

Separate from src/memn2n/figures.py on purpose: the figures of the labs keep their own look.
Fonts come with Matplotlib (STIX), so every computer draws the same figure.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
SINGLE, DOUBLE = 77, 160  # ACL column and text width, in mm

INK, INK_2, RULE, GRID = "#1a1a1a", "#555555", "#8c8c8c", "#e3e3e3"
AGE = "#00907f"      # everything about sentence ages: tau, T_A, T_C, age contrast
CONTENT = "#4a4f5a"  # distractor sentences and content contrast

# Order = darker with more hops, so the models also differ in gray.
MODELS = {
    "BoW": {"color": "#e0722a", "marker": "X", "label": "BoW classifier"},
    "1-hop": {"color": "#2e80d8", "marker": "o", "label": "1-hop"},
    "2-hop": {"color": "#b02c68", "marker": "s", "label": "2-hop"},
    "3-hop": {"color": "#4a3aa7", "marker": "^", "label": "3-hop"},
}
CONDITIONS = {
    "distractors": {"dashes": (), "filled": True, "label": "distractors added"},
    "age_shift": {"dashes": (3.2, 1.6), "filled": False, "label": "age-only control"},
}
HOP3_LIGHT = "#8d7fe0"  # 3-hop extended-RN, only when no-RN is in the same panel
TRAININGS = {"standard": "no-RN", "random_age": "extended-RN"}
ATTENTION = LinearSegmentedColormap.from_list("attention", ["#ffffff", "#c9cfda", "#7d889c", "#3d475c", "#141a28"])


def set_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": RULE, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.3, "lines.markersize": 4.2, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "paper",
    })


def new_figure(width_mm, height_mm):
    """Figure at its final printed size. LaTeX must not scale it."""
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def panel_label(ax, letter, title="", x=0.0, y=1.03):
    """Bold letter and short title, above the panel on the left."""
    return ax.text(x, y, rf"$\bf{{({letter})}}$ {title}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5)


def save(fig, name, folder):
    """Vector PDF and SVG, and a 300 dpi preview in color and in gray."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
    fig.savefig(folder / f"{name}_preview.png", dpi=300)
    with Image.open(folder / f"{name}_preview.png") as image:
        image.convert("RGB").convert("L").save(folder / f"{name}_gray.png", dpi=(300, 300))
