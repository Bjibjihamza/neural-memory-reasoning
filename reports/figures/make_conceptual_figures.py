"""Draw the conceptual figures (diagrams, no experimental data).

Run from the project folder: python reports/figures/make_conceptual_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

from memn2n.figures import LEVEL_COLORS, MODEL_COLORS, save_figure, set_style

OUT = Path(__file__).parent / "conceptual"
INK = "#222222"
GRAY = "#666666"


def box(ax, x, y, w, h, text, color=GRAY, fill="white", size=9):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fill, edgecolor=color, linewidth=1.5))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, start, end, color=GRAY):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4})


def architectures():
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
    for ax in axes:
        ax.set(xlim=(0, 10), ylim=(0, 10))
        ax.axis("off")

    ax, color = axes[0], MODEL_COLORS["BoW"]
    ax.set_title("Bag-of-Words")
    box(ax, 2.7, 9, 4, 1.1, "all story words")
    box(ax, 7.3, 9, 4, 1.1, "question words")
    box(ax, 2.7, 6.6, 4, 1.5, "mean of\nembeddings", color)
    box(ax, 7.3, 6.6, 4, 1.5, "mean of\nembeddings", color)
    box(ax, 5, 4.2, 5, 1.1, "join both vectors", color)
    box(ax, 5, 1.8, 5, 1.1, "answer scores")
    for start, end in [((2.7, 8.45), (2.7, 7.35)), ((7.3, 8.45), (7.3, 7.35)), ((2.7, 5.85), (4, 4.75)),
                       ((7.3, 5.85), (6, 4.75)), ((5, 3.65), (5, 2.35))]:
        arrow(ax, start, end)

    for ax, name, hops in ((axes[1], "1-hop", 1), (axes[2], "3-hop", 3)):
        color = MODEL_COLORS[name]
        ax.set_title(f"{name} MemN2N")
        box(ax, 7.3, 9, 4, 1.1, "question")
        box(ax, 2.3, 5.2, 3.4, 5.4, "memory\n\none slot per\nsentence,\nwith its age")
        ys = {1: [5.2], 3: [7.2, 5.2, 3.2]}[hops]
        top = 8.45
        for k, y in enumerate(ys, start=1):
            box(ax, 7.3, y, 4, 1.1, f"hop {k}", color)
            arrow(ax, (7.3, top), (7.3, y + 0.55))
            arrow(ax, (4, y), (5.3, y), color)
            top = y - 0.55
        arrow(ax, (7.3, top), (7.3, 1.75))
        box(ax, 7.3, 1.2, 4, 1.1, "answer scores")

    save_figure(fig, "fig07a_three_architectures", OUT)
    plt.close(fig)


def lost_order():
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    ax.set(xlim=(0, 19), ylim=(0, 7))
    ax.axis("off")
    ax.text(3.6, 6.5, "Two different stories", ha="center", color=INK, fontsize=10)
    ax.text(9.9, 6.5, "Same bag of words", ha="center", color=INK, fontsize=10)
    ax.text(17, 6.5, "Where is Mary?", ha="center", color=INK, fontsize=10)
    box(ax, 3.6, 4.8, 6.6, 1.8, "1. Mary went to the kitchen.\n2. Mary went to the garden.")
    box(ax, 3.6, 1.6, 6.6, 1.8, "1. Mary went to the garden.\n2. Mary went to the kitchen.")
    box(ax, 9.9, 3.2, 4.4, 2.4, "mary ×2, went ×2,\nto ×2, the ×2,\nkitchen, garden", MODEL_COLORS["BoW"])
    box(ax, 17, 4.8, 3, 1.3, "garden")
    box(ax, 17, 1.6, 3, 1.3, "kitchen")
    arrow(ax, (6.95, 4.8), (7.65, 3.7))
    arrow(ax, (6.95, 1.6), (7.65, 2.7))
    ax.text(13.8, 3.2, "one input,\ntwo answers", ha="center", va="center", fontsize=9, color=INK)
    save_figure(fig, "fig07b_bow_loses_order", OUT)
    plt.close(fig)


def insertion():
    """Clean story next to the same story with three added sentences (Lab 08)."""
    support, added = "#111111", LEVEL_COLORS[10]
    clean = [("1", "John went to the hallway.", GRAY), ("2", "Mary moved to the kitchen.", support),
             ("4", "Daniel moved to the office.", GRAY)]
    longer = [("d2", "Sandra went to the garden.", added), ("1", "John went to the hallway.", GRAY),
              ("2", "Mary moved to the kitchen.", support), ("d1", "Daniel travelled to the garden.", added),
              ("4", "Daniel moved to the office.", GRAY), ("d3", "John journeyed to the bedroom.", added)]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set(xlim=(0, 21), ylim=(0, 9))
    ax.axis("off")
    for x, story, title in ((0.3, clean, "Clean story"), (11.3, longer, "Same story, 3 distractors")):
        ax.text(x + 4.4, 8.5, title, ha="center", color=INK, fontsize=11)
        ax.text(x + 0.5, 7.6, "ID", ha="center", color=GRAY, fontsize=8)
        ax.text(x + 9.1, 7.6, "age", ha="center", color=GRAY, fontsize=8)
        for i, (name, text, color) in enumerate(story):
            y = 6.8 - i * 1.05
            ax.text(x + 0.5, y, name, ha="center", va="center", fontsize=9, color=INK)
            box(ax, x + 4.8, y, 7.4, 0.85, text, color)
            ax.text(x + 9.1, y, str(len(story) - 1 - i), ha="center", va="center", fontsize=9, color=INK)
    ax.text(10.5, 0.2, "Where is Mary?  Answer: kitchen.  Black = supporting fact, green = distractor.",
            ha="center", fontsize=9, color=INK)
    save_figure(fig, "fig08a_distractor_insertion", OUT)
    plt.close(fig)


def two_effects():
    """Why distractors change two things at once, and the control that separates them."""
    added = LEVEL_COLORS[10]
    columns = [
        ("Clean", ["fact", "other"], [1, 0]),
        ("Age shift only", ["fact", None, "other", None], [3, None, 1, None]),
        ("Distractors", ["fact", "distractor", "other", "distractor"], [3, 2, 1, 0]),
    ]
    notes = ["reference", "ages change,\nno added sentence", "ages change and\nadded sentences compete"]
    fig, ax = plt.subplots(figsize=(9.5, 4))
    ax.set(xlim=(0, 18), ylim=(0, 8))
    ax.axis("off")
    for k, (title, slots, ages) in enumerate(columns):
        x = 3 + 6 * k
        ax.text(x, 7.5, title, ha="center", fontsize=11, color=INK)
        for i, (text, age) in enumerate(zip(slots, ages)):
            y = 6.4 - i * 1.15
            if text is None:
                ax.add_patch(plt.Rectangle((x - 1.8, y - 0.45), 3.6, 0.9, facecolor="none",
                                           edgecolor="#bbbbbb", linestyle=":", linewidth=1.2))
                ax.text(x, y, "(empty)", ha="center", va="center", fontsize=8, color=GRAY)
                continue
            box(ax, x, y, 3.6, 0.9, text, added if text == "distractor" else "#111111" if text == "fact" else GRAY)
            ax.text(x + 2.3, y, f"age {age}", va="center", ha="center", fontsize=8, color=INK)
        ax.text(x, 1.1, notes[k], ha="center", va="center", fontsize=9, color=INK)
    save_figure(fig, "fig08b_two_effects", OUT)
    plt.close(fig)


if __name__ == "__main__":
    set_style()
    architectures()
    lost_order()
    insertion()
    two_effects()
