"""Three pilot figures for the visual identity. Reads saved results, trains nothing.

python reports/paper/figures/make_pilots.py

Pilot 3 also reads one Lab 09 checkpoint and the generated distractors, which are not in Git.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

np.linalg.inv(np.eye(2))  # NumPy must start before PyTorch, see experiments/lab09/analyze.py

from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "experiments/lab10")]

import paperstyle as ps  # noqa: E402

OUT = HERE / "pilots"


# ---------------------------------------------------------------- pilot 1: architecture
def box(ax, x, y, w, h, text="", face="white", edge=ps.INK_2, color=ps.INK, size=8, lw=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=face, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color)


def arrow(ax, start, end, color=ps.INK_2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6, lw=0.8, color=color,
                                 shrinkA=0, shrinkB=0))


def line(ax, *points):
    ax.plot(*zip(*points), color=ps.INK_2, lw=0.8, solid_joinstyle="miter")


def architecture():
    fig = ps.new_figure(ps.DOUBLE, 80)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 160), ylim=(-6, 74))
    ax.axis("off")
    ax.text(1, 70.5, r"$\bf{(a)}$ One hop $k$", fontsize=8.5, va="center")
    ax.text(113, 70.5, r"$\bf{(b)}$ MemN2N variants", fontsize=8.5, va="center")

    # story of question QA2-test-0
    story = ["Mary got the milk there.", "John moved to the bedroom.", "Sandra went back to the kitchen.",
             "Mary travelled to the hallway."]
    ax.text(18.5, 63.5, r"sentences $x_i$", ha="center", va="center", color=ps.INK_2)
    ax.text(40.6, 63.5, r"age $\tau_i$", ha="center", va="center", color=ps.AGE)
    for i, sentence in enumerate(story):
        y = 54.5 - 7 * i
        box(ax, 0.5, y, 36.5, 5.6, sentence, size=7.5)
        box(ax, 38.2, y, 5, 5.6, str(3 - i), face=ps.AGE, edge=ps.AGE, color="white")
    line(ax, (44.2, 33.5), (45, 33.5), (45, 60.1), (44.2, 60.1))

    # memories
    formula = {"fontsize": 8.5, "va": "baseline"}
    for y, name, letter in ((50.5, "output memory", "C"), (36.5, "input memory", "A")):
        low = letter == "A" and "m" or "c"
        box(ax, 50, y, 33, 9.6)
        ax.text(66.5, y + 7.2, name, ha="center", va="center", fontsize=7.5, color=ps.INK_2)
        ax.text(69.6, y + 2.3, rf"$\mathbf{{{low}}}_i={{\Sigma}}_j\,\mathbf{{{letter}}}x_{{ij}}+$", ha="right", **formula)
        ax.text(70.4, y + 2.3, rf"$\mathbf{{T}}_{letter}(\tau_i)$", ha="left", color=ps.AGE, **formula)
        arrow(ax, (45, y + 4.8), (50, y + 4.8))

    # attention, read-out, update
    box(ax, 50, 21, 33, 9.6)
    ax.text(66.5, 28.2, "attention", ha="center", va="center", fontsize=7.5, color=ps.INK_2)
    ax.text(66.5, 23.3, r"$p_i^k=\mathrm{softmax}_i(\mathbf{u}^k\!\cdot\mathbf{m}_i)$", ha="center", **formula)
    arrow(ax, (66.5, 36.5), (66.5, 30.6))
    box(ax, 88, 50.5, 19, 9.6)
    ax.text(97.5, 57.7, "read-out", ha="center", va="center", fontsize=7.5, color=ps.INK_2)
    ax.text(97.5, 52.8, r"$\mathbf{o}^k={\Sigma}_i\,p_i^k\,\mathbf{c}_i$", ha="center", **formula)
    arrow(ax, (83, 55.3), (88, 55.3))
    line(ax, (83, 25.8), (92, 25.8))
    arrow(ax, (92, 25.75), (92, 50.5))

    ax.text(12, 16.5, r"question $q$", ha="center", va="center", color=ps.INK_2)
    box(ax, 0.5, 7.5, 23, 5.6, "Where is the milk?", size=7.5)
    arrow(ax, (23.5, 10.3), (30, 10.3))
    ax.text(26.6, 12.6, r"$\mathbf{B}$", ha="center", va="center", fontsize=8.5)
    box(ax, 30, 6.5, 7.5, 7.6, r"$\mathbf{u}^1$", size=9)
    arrow(ax, (37.5, 10.3), (45, 10.3))
    ax.text(41.2, 12.4, r"$k=1$", ha="center", va="center", fontsize=7.5)
    box(ax, 45, 6.5, 10, 7.6, r"$\mathbf{u}^k$", size=9)
    arrow(ax, (52.5, 14.1), (52.5, 21))
    arrow(ax, (55, 10.3), (69, 10.3))
    box(ax, 69, 6.5, 10, 7.6, r"$\mathbf{H}$", face="#eeeeee", size=9)
    arrow(ax, (79, 10.3), (95.1, 10.3))
    ax.add_patch(Circle((97.5, 10.3), 2.4, fc="white", ec=ps.INK_2, lw=0.8))
    line(ax, (96.1, 10.3), (98.9, 10.3))
    line(ax, (97.5, 8.9), (97.5, 11.7))
    arrow(ax, (97.5, 50.5), (97.5, 12.7))
    arrow(ax, (99.9, 10.3), (103.2, 10.3))
    ax.text(103.7, 10.3, r"$\mathbf{u}^{k+1}$", ha="left", va="center", fontsize=9)
    line(ax, (105.5, 7.6), (105.5, 2.6), (50, 2.6))
    arrow(ax, (50, 2.55), (50, 6.5))
    ax.text(78, 2.6, r"next hop, $k\to k+1$", ha="center", va="center", fontsize=7.5, bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.text(20, -3.6, r"before hop 1 only: $\mathbf{u}^1={\Sigma}_j\,\mathbf{B}q_j$", ha="center", fontsize=8.5, va="baseline")
    ax.text(78, -3.6, r"after each hop: $\mathbf{u}^{k+1}=\mathbf{H}\mathbf{u}^k+\mathbf{o}^k$", ha="center", fontsize=8.5, va="baseline")

    # the variants
    for row, (model, tasks) in enumerate((("1-hop", "QA1, QA2, QA3"), ("2-hop", "QA2 only"), ("3-hop", "QA1, QA2, QA3"))):
        y = 52 - 16.5 * row
        look, hops = ps.MODELS[model], int(model[0])
        ax.text(113, y + 9.6, model, fontsize=8, weight="bold", va="center")
        ax.text(122.5, y + 9.6, tasks, fontsize=7.5, va="center", color=ps.INK_2)
        ax.text(113.8, y + 3, r"$q$", ha="center", va="center", fontsize=9)
        x = 115.2
        for hop in range(hops):
            left = 118 + 8.7 * hop
            arrow(ax, (x, y + 3), (left, y + 3))
            box(ax, left, y, 6, 6, str(hop + 1), face=look["color"], edge=look["color"], color="white")
            x = left + 6
        arrow(ax, (x, y + 3), (143.7, y + 3))
        box(ax, 143.7, y, 5, 6, r"$\mathbf{W}$", face="#eeeeee")
        arrow(ax, (148.7, y + 3), (151.3, y + 3))
        ax.text(152.8, y + 2.9, r"$\hat{\mathbf{y}}$", ha="center", va="center", fontsize=9)
        arrow(ax, (154.3, y + 3), (156.9, y + 3))
        ax.text(158.3, y + 3, r"$\hat{a}$", ha="center", va="center", fontsize=9)
    ax.text(113, 12.4, r"All hops of a model share $\mathbf{A}$, $\mathbf{C}$, $\mathbf{T}_A$, $\mathbf{T}_C$, $\mathbf{H}$.",
            fontsize=7.5, va="center")
    ax.text(113, 7.6, r"After $K$ hops, two different outputs:", fontsize=7.5, va="center")
    ax.text(113, 2.6, r"$\hat{\mathbf{y}}=\mathrm{softmax}(\mathbf{W}\mathbf{u}^{K+1})$, probabilities", fontsize=7.5, va="center")
    ax.text(113, -2.2, r"$\hat{a}=\mathrm{arg\,max}_w\,\hat{y}_w$, predicted answer", fontsize=7.5, va="center")
    ps.save(fig, "pilot1_architecture", OUT)
    return fig


# ---------------------------------------------------------------- pilot 2: test accuracy
LEVELS = [0, 5, 10, 20]
OFFSET = {"BoW": 0, "1-hop": -0.45, "2-hop": -0.45, "3-hop": 0.45}  # sentences, only to separate markers
FACTS = {"QA1": "one supporting fact", "QA2": "two supporting facts", "QA3": "three supporting facts"}


def accuracy():
    data = pd.read_csv(ROOT / "experiments/lab09/results_test.csv")
    # learning criterion of the frozen protocol: clean TRAINING accuracy of at least 60 %
    converged = pd.read_csv(ROOT / "experiments/lab09/runs.csv").groupby(["task", "training", "model"]).converged
    assert (converged.nunique() == 1).all()  # the five seeds always agree
    converged = converged.first()
    fig = ps.new_figure(ps.DOUBLE, 104)
    grid = fig.add_gridspec(2, 3, left=0.105, right=0.995, bottom=0.09, top=0.865, wspace=0.1, hspace=0.2,
                            height_ratios=[1.7, 1])
    for row, training in enumerate(ps.TRAININGS):
        for col, task in enumerate(FACTS):
            ax = fig.add_subplot(grid[row, col])
            for model, look in ps.MODELS.items():
                runs = data[(data.task == task) & (data.training == training) & (data.model == model)]
                if runs.empty:
                    continue
                learned = bool(converged[task, training, model])
                for condition, style in ps.CONDITIONS.items():
                    table = runs[runs.condition == condition].pivot(index="seed", columns="level", values="accuracy")
                    if table.empty:
                        continue
                    x = np.array(LEVELS) + OFFSET[model]
                    filled = style["filled"]
                    # mean: the open marker is larger and behind, so both stay visible when they coincide
                    ax.plot(x, table[LEVELS].mean(), color=look["color"], lw=1.3 if learned else 0.6,
                            dashes=style["dashes"], marker=look["marker"], ms=3.1 if filled else 5.2,
                            mfc=look["color"] if filled else "white", mec=look["color"], mew=0.3 if filled else 0.7,
                            zorder=(5 if filled else 3) if learned else (2.6 if filled else 2.4))
                    # smallest and largest seed; hidden when smaller than the marker
                    ax.vlines(x, table[LEVELS].min(), table[LEVELS].max(), color=look["color"], lw=0.7,
                              zorder=2.9 if learned else 2.3)
            ax.set(xlim=(-1.2, 28.4), ylim=(0, 1.04), xticks=LEVELS, yticks=np.arange(0, 1.1, 0.25))
            ax.grid(axis="y")
            ax.tick_params(labelleft=col == 0, labelbottom=row == 1)
            ps.panel_label(ax, "abcdef"[3 * row + col], f"{task}, {FACTS[task]}" if row == 0 else task)
            if col == 0:
                ax.set_ylabel("Test accuracy")
                ax.text(-0.335, 0.5, ps.TRAININGS[training], transform=ax.transAxes, rotation=90, ha="center",
                        va="center", fontsize=8.5, weight="bold")
            if row == 1:
                ax.set_xlabel(r"Distractor budget, $N$")
            if (row, col) == (0, 1):
                brackets(ax, data)
            if (row, col) == (1, 0):
                ax.text(0, 0.28, "BoW classifier: not applicable,\nit has no sentence ages", fontsize=7.5, color=ps.INK_2, va="center",
                        bbox={"fc": "white", "ec": "none", "pad": 1})

    models = [Line2D([], [], color=v["color"], marker=v["marker"], ms=3.8, mew=0.3, lw=1.3, label=v["label"]) for v in ps.MODELS.values()]
    conditions = [Line2D([], [], color=ps.INK, dashes=v["dashes"], lw=1.3, marker="o", ms=3.2 if v["filled"] else 5,
                         mew=0.7, mfc=ps.INK if v["filled"] else "white", label=v["label"]) for v in ps.CONDITIONS.values()]
    seeds = [Line2D([], [], ls="", marker="|", ms=7, mew=0.7, color=ps.INK, label="range of 5 seeds"),
             Line2D([], [], color=ps.INK, lw=0.6, label="thin: task not learned")]
    fig.legend(handles=models, loc="upper left", bbox_to_anchor=(0.095, 1.008), ncol=4, columnspacing=1.4, handlelength=2.2)
    fig.legend(handles=conditions + seeds, loc="upper left", bbox_to_anchor=(0.095, 0.968), ncol=4, columnspacing=1.0, handlelength=2.6)
    ps.save(fig, "pilot2_accuracy", OUT)
    return fig


def brackets(ax, data):
    """The two contrasts of the 3-hop model at N = 20, drawn where they are measured."""
    runs = data[(data.task == "QA2") & (data.training == "standard") & (data.model == "3-hop")]
    mean = runs.groupby(["condition", "level"]).accuracy.mean()
    clean, shifted, full = mean["distractors", 0], mean["age_shift", 20], mean["distractors", 20]
    for top, low, color, text in ((clean, shifted, ps.AGE, "age"), (shifted, full, ps.CONTENT, "content")):
        ax.plot([22.1, 22.6, 22.6, 22.1], [top - .006, top - .006, low + .006, low + .006], color=color, lw=1.1, solid_joinstyle="miter")
        ax.text(23, (top + low) / 2, f"{100 * (top - low):.1f} pp", color=color, fontsize=7.5, va="center")
    ax.text(21.6, 0.985, "age contrast", fontsize=7.5, color=ps.AGE, ha="right", va="center")
    ax.plot([22.6, 22.6], [0.618, low + .006], color=ps.CONTENT, lw=0.5)
    ax.text(28.2, 0.592, "content contrast", fontsize=7.5, color=ps.CONTENT, ha="right", va="center")


# ---------------------------------------------------------------- pilot 3: attention
def attention_example():
    """Same rule as Lab 10: first validation question with 6 to 10 sentences, right with normal ages, wrong with shifted ages."""
    import torch
    from explore import is_correct, load_final_model, prepare, supporting_slots, trace
    data, model = prepare("QA2"), load_final_model("QA2", "3-hop", "standard", 42)
    sizes = torch.tensor([len(m["context"]) for m in data["memories"]])
    failures = ((sizes >= 6) & (sizes <= 10) & is_correct(model, data, data["ages"][0])
                & ~is_correct(model, data, data["ages"][20])).nonzero().flatten()
    i = failures[0].item()
    memory = data["memories"][i]
    anchor, others = supporting_slots(memory)
    result = {"index": i, "candidates": len(failures), "sentences": memory["context"], "question": memory["question"],
              "answer": data["words"][data["answers"][i].item()], "anchor": anchor, "others": others}
    for level in (0, 20):
        ages = data["ages"][level][i:i + 1]
        logits, weights, _ = trace(model, data["stories"][i:i + 1], data["questions"][i:i + 1], ages)
        n = len(memory["context"])
        result[level] = {"ages": ages[0, :n].tolist(), "weights": weights[0, :, :n].T.numpy(),
                         "prediction": data["words"][logits.argmax(dim=-1).item()]}
    return result


def attention():
    e = attention_example()
    n = len(e["sentences"])
    older = next(i for i, s in enumerate(e["sentences"]) if s == "John got the football there.")
    fig = ps.new_figure(ps.DOUBLE, 66)
    axes = [fig.add_axes([0.309, 0.155, 0.185, 0.685]), fig.add_axes([0.555, 0.155, 0.185, 0.685])]
    for ax, level, letter, title in zip(axes, (0, 20), "ab", ("Normal ages", "Age-only control, $N=20$")):
        cell = e[level]
        for slot in range(n):
            for hop in range(3):
                p = float(cell["weights"][slot, hop])
                ax.add_patch(Rectangle((hop + 0.02, slot + 0.03), 0.96, 0.94, fc=ps.ATTENTION(p), ec="#d9d9d9", lw=0.4))
                if p >= 0.05:
                    ax.text(hop + 0.5, slot + 0.53, f"{p:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if p > 0.45 else ps.INK)
            ax.text(-0.33, slot + 0.53, str(cell["ages"][slot]), ha="center", va="center", fontsize=8, color=ps.AGE)
        ax.text(-0.33, -0.42, r"$\tau_i$", ha="center", va="center", fontsize=8.5, color=ps.AGE)
        ax.set(xlim=(0, 3), ylim=(n, 0), yticks=[], xticks=[0.5, 1.5, 2.5])
        ax.set_xticklabels(["hop 1", "hop 2", "hop 3"], fontsize=8)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=1.5)
        for side in ax.spines.values():
            side.set_visible(False)
        right = cell["prediction"] == e["answer"]
        ax.text(1.5, n + 0.62, f"answer: {cell['prediction']} ({'correct' if right else 'wrong'})", ha="center",
                va="center", fontsize=8, weight="normal" if right else "bold")
        ps.panel_label(ax, letter, title, x=-0.17, y=1.115)

    ax = axes[0]
    for slot, sentence in enumerate(e["sentences"]):
        role = slot == e["anchor"], slot in e["others"], slot == older
        ax.text(-0.86, slot + 0.53, sentence, ha="right", va="center", fontsize=7.8, weight="bold" if any(role) else "normal",
                color=ps.INK if any(role) else ps.INK_2)
        if any(role):
            marker, face = (("D", ps.INK), ("D", "white"), ("v", "white"))[role.index(True)]
            ax.plot(-0.68, slot + 0.53, marker=marker, ms=3.6, mfc=face, mec=ps.INK, mew=0.7, clip_on=False)
    fig.text(0.004, 0.938, e["question"], fontsize=8.5, style="italic", va="center")
    keys = [Line2D([], [], ls="", marker="D", ms=3.6, mfc=ps.INK, mec=ps.INK, mew=0.7, label="anchor supporting fact"),
            Line2D([], [], ls="", marker="D", ms=3.6, mfc="white", mec=ps.INK, mew=0.7, label="other supporting fact"),
            Line2D([], [], ls="", marker="v", ms=3.6, mfc="white", mec=ps.INK, mew=0.7, label="older event, same object")]
    fig.legend(handles=keys, loc="lower left", bbox_to_anchor=(-0.008, -0.02), ncol=3, handletextpad=0.1, columnspacing=0.9)

    bar = fig.add_axes([0.86, 0.024, 0.11, 0.032])
    for i in range(20):  # drawn as rectangles, so that the file stays without images
        bar.add_patch(Rectangle((i / 20, 0), 1 / 20 + 0.004, 1, fc=ps.ATTENTION((i + 0.5) / 20), ec="none"))
    bar.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    bar.spines[["top", "right"]].set_visible(True)
    for x, text, side in ((-0.06, "attention  0", "right"), (1.06, "1", "left")):
        bar.text(x, 0.45, text, ha=side, va="center", fontsize=7.5, transform=bar.transAxes)

    # mean over all 1,000 validation questions, one line per seed; a question without such a sentence counts as 0
    table = pd.read_csv(ROOT / "experiments/lab10/results/attention_by_kind.csv")
    table = table[(table.task == "QA2") & (table.training == "standard") & (table.hop == 1)]
    ax = fig.add_axes([0.825, 0.155, 0.17, 0.685])
    for kind, marker, face, name, y in (("anchor", "D", ps.INK, "anchor", 0.80), ("same object", "v", "white", "older event,\nsame object", 0.36)):
        wide = table.pivot(index="seed", columns="ages of level", values=kind)
        for seed in wide.index:
            ax.plot([0, 1], wide.loc[seed, [0, 20]], color=ps.RULE, lw=0.7, marker=marker, ms=3.8, mfc=face, mec=ps.INK, mew=0.7)
        ax.text(0.42, y if kind == "same object" else 0.92, name, fontsize=7.5, ha="center" if kind != "anchor" else "left", va="center", color=ps.INK)
    ax.set(xlim=(-0.25, 1.3), ylim=(0, 1.02), xticks=[0, 1], yticks=np.arange(0, 1.1, 0.25))
    ax.set_xticklabels(["normal", "age-only"], fontsize=8)
    ax.grid(axis="y")
    ax.set_ylabel("Mean attention, hop 1", labelpad=2)
    ps.panel_label(ax, "c", "All questions", x=-0.36, y=1.115)
    ps.save(fig, "pilot3_attention", OUT)
    return fig, e


# ---------------------------------------------------------------- style sheet, one column
def style_sheet():
    fig = ps.new_figure(ps.SINGLE, 84)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 77), ylim=(0, 84))
    ax.axis("off")

    def heading(y, text):
        ax.text(1, y, text, fontsize=8.5, weight="bold", va="center")

    heading(81, "Models")
    for i, look in enumerate(ps.MODELS.values()):
        y = 76 - 4.6 * i
        ax.plot([2, 8, 14], [y] * 3, color=look["color"], marker=look["marker"], ms=3.1, mew=0.3)
        ax.plot([18, 24, 30], [y] * 3, color=look["color"], marker=look["marker"], ms=5.2, mfc="white", mew=0.7, dashes=(3.2, 1.6))
        ax.plot([34, 40, 46], [y] * 3, color=look["color"], marker=look["marker"], ms=3.1, mew=0.3, lw=0.6)
        ax.text(49, y, look["label"], va="center")
    for x, text in ((8, "distractors"), (24, "ages only"), (40, "not learned")):
        ax.text(x, 57.6, text, fontsize=7.5, ha="center", va="center", color=ps.INK_2)
    heading(52, "Contrasts")
    for x, color, hatch, text in ((2, ps.AGE, "", "age"), (32, ps.CONTENT, "////", "content")):
        ax.add_patch(Rectangle((x, 45), 10, 4, fc=color if not hatch else "white", ec=color, hatch=hatch, lw=0.7))
        ax.text(x + 12, 47, text, va="center")
    heading(40, "Attention")
    for i in range(11):
        ax.add_patch(Rectangle((2 + 5.4 * i, 33), 5.4, 4, fc=ps.ATTENTION(i / 10), ec="#d9d9d9", lw=0.4))
        ax.text(4.7 + 5.4 * i, 35, f"{i / 10:.1f}", ha="center", va="center", fontsize=7.5, color="white" if i > 4.5 else ps.INK)
    heading(28, "Sentence roles")
    for x, marker, face, text in ((3, "D", ps.INK, "anchor"), (17, "D", "white", "other support"), (39, "v", "white", "older, same object")):
        ax.plot(x, 23.5, marker=marker, ms=3.6, mfc=face, mec=ps.INK, mew=0.7)
        ax.text(x + 2, 23.5, text, va="center")
    heading(18, "Text")
    ax.text(1, 13.6, r"$\bf{(a)}$ Panel title, 8.5 pt", fontsize=8.5, va="center")
    ax.text(1, 9.2, "Labels and legends, 8 pt", va="center")
    ax.text(1, 5, "Ticks and notes, 7.5 pt", fontsize=7.5, va="center")
    ax.text(40, 13.6, r"$\mathbf{m}_i=\Sigma_j\,\mathbf{A}x_{ij}+\mathbf{T}_A(\tau_i)$", fontsize=8.5, va="center")
    ax.text(40, 9.2, r"$\mathbf{u}^{k+1}=\mathbf{H}\mathbf{u}^k+\mathbf{o}^k$", fontsize=8.5, va="center")
    ax.text(40, 5, r"$\Delta_{\mathrm{age}}(N),\ \Delta_{\mathrm{content}}(N)$", fontsize=8.5, va="center")
    ps.save(fig, "style_sheet", OUT)


if __name__ == "__main__":
    ps.set_style()
    style_sheet()
    architecture()
    accuracy()
    _, example = attention()
    print("question", example["index"], "| candidates", example["candidates"], "|", example["question"], example["answer"])
