"""Draw the age-shift diagnostic from results/age_shift_qa1.csv (no training needed)."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from memn2n.figures import MODEL_COLORS, save_figure, set_style

HERE = Path(__file__).parent


def main():
    values = defaultdict(list)
    with open(HERE / "results/age_shift_qa1.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            for condition in ("age_shift_accuracy", "distractor_accuracy"):
                values[row["training"], row["hops"], condition, int(row["level"])].append(float(row[condition]))
    levels = sorted({key[3] for key in values})
    seeds = len(next(iter(values.values())))

    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    titles = {"standard": "Standard clean training", "random_age": "Random empty ages in training"}
    for ax, (training, title) in zip(axes, titles.items()):
        for hops in ("1", "3"):
            name = f"{hops}-hop"
            for condition, style, label in (("age_shift_accuracy", "--", "age shift only"),
                                            ("distractor_accuracy", "-", "distractors")):
                runs = [values[training, hops, condition, n] for n in levels]
                ax.plot(levels, [sum(r) / len(r) for r in runs], style, color=MODEL_COLORS[name],
                        marker="o", markersize=5, label=f"{name}, {label}")
                ax.fill_between(levels, [min(r) for r in runs], [max(r) for r in runs],
                                color=MODEL_COLORS[name], alpha=0.12, linewidth=0)
        ax.axhline(1 / 6, color="#666666", linestyle=":", linewidth=1, label="random guess (1/6)")
        ax.set(title=title, xlabel="Added distractors", xticks=levels, ylim=(0, 1.03))
    axes[0].set_ylabel(f"QA1 validation accuracy\n(mean and range, {seeds} seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save_figure(fig, "fig_age_shift_diagnostic", HERE / "figures")


if __name__ == "__main__":
    main()
