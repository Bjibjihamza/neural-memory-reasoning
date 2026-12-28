"""Figures of the article, from saved tables only: no training, no evaluation.

python reports/article/figures/make_figures.py

Same visual identity as reports/paper/figures/DESIGN_SYSTEM.md (colors, markers, line types), drawn larger for a page of 150 mm.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = ROOT / "reports/paper/figures"
sys.path.insert(0, str(PAPER))
import make_pilots as mp  # noqa: E402
import paperstyle as ps  # noqa: E402

LAB09, FOLLOW = ROOT / "experiments/lab09", ROOT / "experiments/lab12_followup"
LEARNED = [("QA1", "1-hop"), ("QA1", "3-hop"), ("QA2", "2-hop"), ("QA2", "3-hop"), ("QA3", "3-hop")]
SEEDS = [42, 43, 44, 45, 46]
WIDTH = 150
FACTS = {"QA1": "one supporting fact", "QA2": "two supporting facts", "QA3": "three supporting facts"}


def set_style():
    ps.set_style()
    ps.plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                            "lines.linewidth": 1.5, "lines.markersize": 5.2})


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
    ps.plt.close(fig)


def label(ax, letter, title, x=0.0, y=1.04):
    ax.text(x, y, (rf"$\bf{{({letter})}}$ " if letter else "") + title, transform=ax.transAxes, fontsize=10, ha="left", va="bottom")


def interval(values):
    half = student.ppf(0.975, 4) * values.std(ddof=1) / np.sqrt(5)
    return values.mean() - half, values.mean() + half


def fig01_control():
    e = pd.read_json(PAPER / "data/control_example.json", typ="series")
    n, height, step, top = len(e.ids), 101, 6.7, 78
    fig = ps.new_figure(WIDTH, height)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(0, height))
    ax.axis("off")
    xs = [81, 111, 141]
    ax.text(0.5, 96.5, r"$\bf{Question:}$ Where is the milk?", va="center", fontsize=10.5)
    ax.text(0.5, 91, r"$\bf{Answer:}$ bathroom", va="center", fontsize=10.5)
    for x, text in zip(xs, ("Clean\nstory", "Age-only\ncontrol", "Distractors\nadded")):
        ax.text(x, 94, text, ha="center", va="center", fontsize=10, weight="bold", linespacing=1.05)
    ax.text(62, 84.6, r"age $\tau_i$ of each sentence", color=ps.AGE, ha="right", va="center", fontsize=9.5)
    ax.annotate("", (73, 84.6), (63, 84.6), arrowprops={"arrowstyle": "-|>", "color": ps.AGE, "lw": 0.9, "mutation_scale": 8})
    clean = e.clean_ids
    for slot, (sentence, name) in enumerate(zip(e.sentences, e.ids)):
        y = top - step * slot
        extra, support = name.startswith("d"), slot == e.anchor or slot in e.others
        ax.text(62, y, sentence, ha="right", va="center", fontsize=10, color=ps.CONTENT if extra else ps.INK,
                style="italic" if extra else "normal", weight="bold" if support else "normal")
        if support:
            ax.plot(66.5, y, marker="D", ms=4.6, mfc=ps.INK if slot == e.anchor else "white", mec=ps.INK, mew=0.9)
        shifted = n - 1 - slot
        ages = (None if extra else len(clean) - 1 - clean.index(name), None if extra else shifted, shifted)
        for i, (x, age) in enumerate(zip(xs, ages)):
            if age is None:
                ax.text(x, y, "–", ha="center", va="center", color=ps.RULE)
                continue
            ax.add_patch(Rectangle((x - 7, y - 2.7), 14, 5.4, fc="white" if extra else ps.AGE, ec=ps.CONTENT if extra else ps.AGE,
                                   hatch="/////" if extra else None, lw=0.8))
            ax.text(x, y - 0.15, str(age), ha="center", va="center", fontsize=10.5, color=ps.INK if extra else "white", weight="normal" if extra else "bold",
                    bbox={"fc": "white", "ec": "none", "pad": 1.2} if extra else None)
        if slot == e.anchor:
            ax.annotate("", (xs[1] - 8, y), (xs[0] + 8, y), arrowprops={"arrowstyle": "-|>", "color": ps.AGE, "lw": 1.2, "mutation_scale": 9})
    base = top - step * (n - 1) - 4.6
    for left, right, color, name, detail in ((xs[0], xs[1], ps.AGE, "age contrast", "only the ages change"), (xs[1], xs[2], ps.CONTENT, "content contrast", "sentences are added")):
        ax.plot([left + 0.8, left + 0.8, right - 0.8, right - 0.8], [base, base - 1.9, base - 1.9, base], color=color, lw=1.3, solid_joinstyle="miter")
        ax.text((left + right) / 2, base - 4.8, name, color=color, ha="center", va="center", fontsize=9.5, weight="bold")
        ax.text((left + right) / 2, base - 8.9, detail, color=color, ha="center", va="center", fontsize=8.6)
    for y, face, text in ((base - 3.2, ps.INK, "who last took the milk (the anchor)"), (base - 7.6, "white", "where that person went")):
        ax.plot(2, y, marker="D", ms=4.6, mfc=face, mec=ps.INK, mew=0.9)
        ax.text(5, y, text, va="center", fontsize=9.5)
    ax.text(0.6, base - 12, "italic: distractor", va="center", fontsize=9.5, style="italic", color=ps.CONTENT)
    save(fig, "fig01_control")


def fig03_accuracy():
    data = pd.read_csv(LAB09 / "results_test.csv").query("training == 'standard'")
    fig = ps.new_figure(WIDTH, 80)
    axes = fig.subplots(1, 3, sharey=True, gridspec_kw={"left": 0.088, "right": 0.985, "bottom": 0.145, "top": 0.755, "wspace": 0.12})
    levels = [0, 5, 10, 20]
    for ax, letter, task in zip(axes, "abc", FACTS):
        for model in [m for t, m in LEARNED if t == task]:
            look, shift = ps.MODELS[model], 0.35 if model == "3-hop" else -0.35
            for condition, style in ps.CONDITIONS.items():
                wide = data[(data.task == task) & (data.model == model) & (data.condition == condition)].pivot(index="seed", columns="level", values="accuracy")
                x, filled = np.array(levels) + shift, style["filled"]
                ax.plot(x, 100 * wide[levels].mean(), color=look["color"], dashes=style["dashes"], marker=look["marker"], ms=4.2 if filled else 6.6,
                        mfc=look["color"] if filled else "white", mec=look["color"], mew=0.3 if filled else 0.9, zorder=5 if filled else 3)
                ax.vlines(x, 100 * wide[levels].min(), 100 * wide[levels].max(), color=look["color"], lw=0.9, zorder=2.9)
        ax.set(xlim=(-1.5, 21.5), ylim=(50, 102), xticks=levels, yticks=range(50, 101, 10), xlabel="Distractors, $N$")
        ax.grid(axis="y")
        label(ax, letter, f"{task}, {FACTS[task].replace('supporting ', '')}")
    axes[0].set_ylabel("Test accuracy (%)")
    models = [Line2D([], [], color=v["color"], marker=v["marker"], ms=5, mew=0.3, label=v["label"]) for k, v in ps.MODELS.items() if k != "BoW"]
    styles = [Line2D([], [], color=ps.INK, dashes=v["dashes"], marker="o", ms=4.2 if v["filled"] else 6.6, mew=0.9, mfc=ps.INK if v["filled"] else "white", label=v["label"]) for v in ps.CONDITIONS.values()]
    fig.legend(handles=models, loc="upper left", bbox_to_anchor=(0.075, 1.02), ncol=3, columnspacing=1.8, handlelength=2.2)
    fig.legend(handles=styles, loc="upper left", bbox_to_anchor=(0.075, 0.945), ncol=2, columnspacing=1.8, handlelength=2.8)
    save(fig, "fig03_accuracy")


def fig04_contrasts():
    table = pd.read_csv(LAB09 / "effects.csv").query("level == 20 and training == 'standard'")
    fig = ps.new_figure(WIDTH, 98)
    ax = fig.add_axes([0.165, 0.125, 0.575, 0.765])
    for y, (task, model) in enumerate(LEARNED):
        runs, look = table[(table.task == task) & (table.model == model)].sort_values("seed"), ps.MODELS[model]
        for part, dy, color, hatch in (("age_part", -0.2, ps.AGE, None), ("content_part", 0.2, ps.CONTENT, "/////")):
            values = 100 * runs[part].to_numpy()
            assert len(values) == 5
            low, high = interval(values)
            ax.barh(y + dy, values.mean(), height=0.35, fc="white" if hatch else color, ec=color, hatch=hatch, lw=0.8, zorder=2)
            ax.plot(values, y + dy + np.linspace(-0.09, 0.09, 5), ls="", marker="o", ms=3.8, mfc="white", mec=ps.INK, mew=0.7, zorder=4)
            planned = (task, model, part) == ("QA2", "3-hop", "content_part")
            text = f"{values.mean():.1f}  [{low:.1f}, {high:.1f}]".replace("-", "−")
            ax.text(1.04, y + dy, text, transform=ax.get_yaxis_transform(), va="center", fontsize=9.5, color=color)
            if planned:
                ax.text(1.33, y + dy, "P", transform=ax.get_yaxis_transform(), va="center", fontsize=10.5, weight="bold")
        ax.text(-0.075, y, f"{task}  {model}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10)
        ax.plot(-0.045, y, transform=ax.get_yaxis_transform(), marker=look["marker"], ms=5.8, color=look["color"], clip_on=False)
        if y in (1, 3):
            ax.axhline(y + 0.5, color=ps.GRID, lw=0.9, zorder=0)
    ax.text(1.04, -0.62, "mean and 95% interval", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=ps.INK_2)
    ax.axvline(0, color=ps.INK, lw=0.8, zorder=3)
    ax.set(xlim=(-1, 34), ylim=(4.5, -0.5), yticks=[], xlabel="Loss of accuracy with 20 distractors (pp)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    keys = [Patch(fc=ps.AGE, ec=ps.AGE, label="age contrast"), Patch(fc="white", ec=ps.CONTENT, hatch="/////", label="content contrast"),
            Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=ps.INK, mew=0.7, label="one seed")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.15, 1.015), ncol=3, columnspacing=1.8, handlelength=1.8)
    save(fig, "fig04_contrasts")


def fig05_primary():
    row = pd.read_csv(FOLLOW / "draws.csv").set_index("quantity").loc["P"]
    each = pd.read_csv(FOLLOW / "draws_each.csv").query("quantity == 'P'")
    first = pd.read_csv(LAB09 / "hypotheses.csv").set_index("hypothesis").loc["P"]
    original, averaged = (100 * np.array([float(v) for v in text.split()]) for text in (first["values"], row["values"]))
    color = ps.MODELS["3-hop"]["color"]
    fig = ps.new_figure(WIDTH, 92)
    a, b = fig.subplots(1, 2, gridspec_kw={"left": 0.205, "right": 0.985, "bottom": 0.13, "top": 0.835, "wspace": 0.12, "width_ratios": [1.75, 1]})
    for y, seed in enumerate(SEEDS):
        a.plot([0, original[y]], [y, y], color=ps.RULE, lw=0.8, zorder=1)
        a.plot(averaged[y], y, marker="^", ms=8.4, mfc="white", mec=color, mew=1.0, zorder=2)
        a.plot(original[y], y, marker="^", ms=5, color=color, zorder=3)
    rows = [("training seeds", first.seed_low, first.seed_high, first["mean"], True), ("test stories", first.story_low, first.story_high, first["mean"], True),
            ("seeds, 20 new draws", row.seed_low, row.seed_high, row["mean"], False)]
    for i, (_, low, high, mean, planned) in enumerate(rows):
        y = 5.7 + i
        a.plot([100 * low, 100 * high], [y, y], color=ps.INK, lw=2.4 if planned else 1.2, solid_capstyle="butt")
        a.plot(100 * mean, y, marker="D", ms=5.6, mfc=ps.INK if planned else "white", mec=ps.INK, mew=0.9, zorder=3)
    a.axhline(4.85, color=ps.GRID, lw=0.9)
    a.set(xlim=(-0.6, 11.4), ylim=(8.35, -0.6), yticks=[*range(5), 5.7, 6.7, 7.7], xlabel="Content contrast (pp)")
    a.set_yticklabels([f"seed {s}" for s in SEEDS] + [r[0] for r in rows], fontsize=9.5)
    counts = {}
    for value in sorted(100 * each["mean"]):
        place = round(value / 0.25)
        counts[place] = counts.get(place, 0) + 1
        good = value >= 5
        b.plot(place * 0.25, counts[place], marker="o", ms=7, mfc=ps.INK_2 if good else "white", mec=ps.INK, mew=0.9)
    assert sum(counts.values()) == 20 and (each.verdict == "supported").sum() == 16 == (each["mean"] >= 0.05).sum()
    b.set(xlim=(2.9, 7.1), ylim=(0.2, 9.5), yticks=[], xticks=[3, 4, 5, 6, 7], xlabel="Mean over seeds (pp)")
    b.text(7.05, 8.4, "16 draws:\nsupported", ha="right", va="center", fontsize=9.5)
    b.text(2.95, 8.4, "4 draws:\ninconclusive", ha="left", va="center", fontsize=9.5)
    for ax, letter, title in ((a, "a", "Five trained models"), (b, "b", "Twenty new draws")):
        ax.axvline(5, color=ps.INK, lw=1.1, dashes=(1.6, 1.2), zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        label(ax, letter, title, y=1.02)
    a.axvline(0, color=ps.INK, lw=0.8, zorder=0)
    a.grid(axis="x")
    keys = [Line2D([], [], ls="", marker="^", ms=5, color=color, label="original draw"), Line2D([], [], ls="", marker="^", ms=8, mfc="white", mec=color, mew=1, label="mean of 20 new draws"),
            Line2D([], [], color=ps.INK, lw=2.4, marker="D", ms=5.2, label="planned interval")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.19, 1.015), ncol=3, columnspacing=1.6, handlelength=1.8)
    save(fig, "fig05_primary")


LAB10, DATA = ROOT / "experiments/lab10/results", PAPER / "data"
TASKS = ["QA1", "QA2", "QA3"]
HOP3 = ps.MODELS["3-hop"]["color"]
NOISE = {"standard": ("no noise", "white"), "original_rn": ("original noise", ps.HOP3_LIGHT), "random_age": ("extended noise", HOP3)}  # darker fill = more noise


def fig02_model():
    """One hop, larger than in the long manuscript, with the three depths below."""
    fig = ps.new_figure(WIDTH, 112)
    ax = fig.add_axes([0, 0.165, 1, 0.835])
    ax.set(xlim=(0, 110), ylim=(0, 68.6))
    ax.axis("off")
    small, formula = 9.2, {"fontsize": 11, "va": "baseline"}
    ax.text(0.5, 67, r"$\bf{(a)}$ One hop $k$", fontsize=10, va="center")
    story = ["Mary got the milk there.", "John moved to the bedroom.", "Sandra went back to the kitchen.", "Mary travelled to the hallway."]
    ax.text(18.5, 62.6, r"sentences $x_i$", ha="center", va="center", color=ps.INK_2, fontsize=9.5)
    ax.text(40.9, 62.6, r"age $\tau_i$", ha="center", va="center", color=ps.AGE, fontsize=9.5)
    for i, sentence in enumerate(story):
        y = 53.7 - 7 * i
        mp.box(ax, 0.3, y, 37, 5.8, sentence, size=small)
        mp.box(ax, 38.4, y, 5, 5.8, str(3 - i), face=ps.AGE, edge=ps.AGE, color="white", size=10)
    mp.line(ax, (44.2, 32.7), (45, 32.7), (45, 59.5), (44.2, 59.5))
    for y, title, letter, low in ((49.7, "output memory", "C", "c"), (35.7, "input memory", "A", "m")):
        mp.box(ax, 50, y, 34, 10)
        ax.text(67, y + 7.6, title, ha="center", va="center", fontsize=small, color=ps.INK_2)
        ax.text(70.6, y + 2.3, rf"$\mathbf{{{low}}}_i={{\Sigma}}_j\,\mathbf{{{letter}}}x_{{ij}}+$", ha="right", **formula)
        ax.text(71.2, y + 2.3, rf"$\mathbf{{T}}_{letter}(\tau_i)$", ha="left", color=ps.AGE, **formula)
        mp.arrow(ax, (45, y + 5), (50, y + 5))
    mp.box(ax, 50, 20.2, 34, 10)
    ax.text(67, 27.8, "attention", ha="center", va="center", fontsize=small, color=ps.INK_2)
    ax.text(67, 22.5, r"$p_i^k=\mathrm{softmax}_i(\mathbf{u}^k\!\cdot\mathbf{m}_i)$", ha="center", **formula)
    mp.arrow(ax, (67, 35.7), (67, 30.2))
    mp.box(ax, 88.5, 49.7, 21, 10)
    ax.text(99, 57.3, "read-out", ha="center", va="center", fontsize=small, color=ps.INK_2)
    ax.text(99, 52, r"$\mathbf{o}^k={\Sigma}_i\,p_i^k\,\mathbf{c}_i$", ha="center", **formula)
    mp.arrow(ax, (84, 54.7), (88.5, 54.7))
    mp.line(ax, (84, 25.2), (92, 25.2))
    mp.arrow(ax, (92, 25.15), (92, 49.7))
    ax.text(12, 16.6, r"question $q$", ha="center", va="center", color=ps.INK_2, fontsize=9.5)
    mp.box(ax, 0.3, 7.5, 24, 5.8, "Where is the milk?", size=small)
    mp.arrow(ax, (24.3, 10.4), (31, 10.4))
    ax.text(27.4, 12.9, r"$\mathbf{B}$", ha="center", va="center", fontsize=10.5)
    mp.box(ax, 31, 6.5, 7.5, 7.8, r"$\mathbf{u}^1$", size=11)
    mp.arrow(ax, (38.5, 10.4), (46, 10.4))
    ax.text(42, 12.8, r"$k=1$", ha="center", va="center", fontsize=small)
    mp.box(ax, 46, 6.5, 10, 7.8, r"$\mathbf{u}^k$", size=11)
    mp.arrow(ax, (53.5, 14.3), (53.5, 20.2))
    mp.arrow(ax, (56, 10.4), (70, 10.4))
    mp.box(ax, 70, 6.5, 10, 7.8, r"$\mathbf{H}$", face="#eeeeee", size=11)
    mp.arrow(ax, (80, 10.4), (96.6, 10.4))
    ax.add_patch(Circle((99, 10.4), 2.4, fc="white", ec=ps.INK_2, lw=0.8))
    mp.line(ax, (97.6, 10.4), (100.4, 10.4))
    mp.line(ax, (99, 9), (99, 11.8))
    mp.arrow(ax, (99, 49.7), (99, 12.8))
    mp.arrow(ax, (101.4, 10.4), (104, 10.4))
    ax.text(104.3, 10.4, r"$\mathbf{u}^{k+1}$", ha="left", va="center", fontsize=11)
    mp.line(ax, (106, 7.4), (106, 2.4), (51, 2.4))
    mp.arrow(ax, (51, 2.35), (51, 6.5))
    ax.text(79, 2.4, r"next hop, $k\to k+1$", ha="center", va="center", fontsize=small, bbox={"fc": "white", "ec": "none", "pad": 1.5})
    low = fig.add_axes([0, 0, 1, 0.15])
    low.set(xlim=(0, 150), ylim=(0, 16.8))
    low.axis("off")
    low.text(0.7, 14.4, r"$\bf{(b)}$ Three depths", fontsize=10, va="center")
    for x, model in ((2, "1-hop"), (46, "2-hop"), (98, "3-hop")):
        look, hops = ps.MODELS[model], int(model[0])
        low.text(x, 5.2, r"$q$", ha="center", va="center", fontsize=11)
        left = x + 5
        mp.arrow(low, (x + 1.6, 5.2), (left, 5.2))
        for hop in range(hops):
            mp.box(low, left, 1.7, 7, 7, str(hop + 1), face=look["color"], edge=look["color"], color="white", size=10)
            mp.arrow(low, (left + 7, 5.2), (left + 10, 5.2))
            left += 10
        mp.box(low, left, 1.7, 6.5, 7, r"$\mathbf{W}$", face="#eeeeee", size=10.5)
        mp.arrow(low, (left + 6.5, 5.2), (left + 9.7, 5.2))
        low.text(left + 11.4, 5, r"$\hat{\mathbf{y}}$", ha="center", va="center", fontsize=11)
    save(fig, "fig02_model")


def training_runs():
    old = pd.read_csv(LAB09 / "results_test.csv").query("model == '3-hop'")
    return pd.concat([old, pd.read_csv(FOLLOW / "results_original_rn.csv")])


def noise_keys(**look):
    return [Line2D([], [], color=HOP3, marker="^", ms=6.2, mfc=fill, mec=HOP3, mew=1.0, label=name, **look) for name, fill in NOISE.values()]


def ranges(ax, x, wide, color, zorder=2.9):
    ax.vlines(x, wide.min(), wide.max(), color=color, lw=0.9, zorder=zorder)


def fig06_noise():
    data = training_runs()
    fig = ps.new_figure(WIDTH, 128)
    axes = fig.subplots(2, 3, gridspec_kw={"left": 0.155, "right": 0.985, "bottom": 0.09, "top": 0.89, "wspace": 0.12, "hspace": 0.62, "height_ratios": [1, 1.12]})
    for col, task in enumerate(TASKS):
        ax = axes[0, col]
        wide = {n: data[(data.task == task) & (data.training == n)].pivot(index=["condition", "level"], columns="seed", values="accuracy") for n in NOISE}
        for noise, (_, fill) in NOISE.items():
            runs = 100 * wide[noise].loc["distractors"].T
            ranges(ax, runs.columns, runs, HOP3)
            ax.plot(runs.columns, runs.mean(), color=HOP3, lw=1.3, marker="^", ms=6.2, mfc=fill, mec=HOP3, mew=1.0, zorder=4)
        ax.set(xlim=(-1.2, 21.2), ylim=(60, 102), xticks=[0, 5, 10, 20], yticks=range(60, 101, 10), xlabel="Distractors, $N$")
        ax.grid(axis="y")
        ax.tick_params(labelleft=col == 0)
        label(ax, "abc"[col], task)
        ax = axes[1, col]
        for y, noise in enumerate(NOISE):
            w = wide[noise].loc
            for v, dy, color, hatch in ((100 * (w["distractors", 0] - w["age_shift", 20]), -0.2, ps.AGE, None), (100 * (w["age_shift", 20] - w["distractors", 20]), 0.2, ps.CONTENT, "/////")):
                ax.barh(y + dy, v.mean(), height=0.35, fc="white" if hatch else color, ec=color, hatch=hatch, lw=0.8, zorder=2)
                ax.plot(v.to_numpy(), y + dy + np.linspace(-0.09, 0.09, 5), ls="", marker="o", ms=3.4, mfc="white", mec=ps.INK, mew=0.7, zorder=4)
                ax.text(max(v.max(), 0) + 1.9, y + dy, f"{v.mean():.1f}", va="center", fontsize=9, zorder=3, bbox={"fc": "white", "ec": "none", "pad": 0.6})
        ax.axvline(0, color=ps.INK, lw=0.8, zorder=3)
        ax.axvline(5, color=ps.INK, lw=1.1, dashes=(1.6, 1.2), zorder=1)
        ax.set(xlim=(-2, 40), ylim=(2.5, -0.5), yticks=range(3), xticks=[0, 10, 20, 30], xlabel="Loss with $N=20$ (pp)")
        ax.set_yticklabels([name for name, _ in NOISE.values()] if col == 0 else [], fontsize=9.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        label(ax, "def"[col], task)
    axes[0, 0].set_ylabel("Test accuracy (%)")
    fig.legend(handles=noise_keys(lw=1.3), loc="upper center", bbox_to_anchor=(0.56, 1.008), ncol=3, columnspacing=2.2, handlelength=2.2)
    keys = [Patch(fc=ps.AGE, ec=ps.AGE, label="age contrast"), Patch(fc="white", ec=ps.CONTENT, hatch="/////", label="content contrast"),
            Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=ps.INK, mew=0.7, label="one seed"), Line2D([], [], color=ps.INK, lw=1.1, dashes=(1.6, 1.2), label="5 pp")]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(0.56, 0.484), ncol=4, columnspacing=1.8, handlelength=1.8)
    save(fig, "fig06_noise")


def fig07_anchor_ages():
    ages = pd.read_csv(DATA / "anchor_ages.csv")
    fig = ps.new_figure(WIDTH, 124)
    top = fig.add_gridspec(1, 3, left=0.09, right=0.99, bottom=0.61, top=0.895, wspace=0.12)
    x = np.arange(25)
    for col, task in enumerate(TASKS):
        ax = fig.add_subplot(top[col])
        share = {s: 100 * g.set_index("age").questions.reindex(x, fill_value=0) / g.questions.sum() for s, g in ages[ages.task == task].groupby("source")}
        ax.bar(x, share["training, no-RN"], width=0.92, color="#c9c9c9", zorder=2)
        wide_noise = share["training, extended-RN"]
        ax.step(np.r_[-0.5, x + 0.5], np.r_[wide_noise[0], wide_noise], where="pre", color=HOP3, lw=1.0, dashes=(1.4, 1.2), zorder=3)
        ax.bar(x, share["test, N=20"], width=0.45, color=ps.AGE, zorder=4)
        ax.axvline(4.5, color=ps.INK, lw=0.8, zorder=1)
        ax.text(6.2, 27, f"{int(round(100 - share['test, N=20'][:5].sum(), 6) + 0.5)}% of the\ntest questions\nbeyond age 4", fontsize=9, color=ps.AGE, va="center", linespacing=1.15)
        ax.set(xlim=(-0.8, 24.5), ylim=(0, 50), xticks=[0, 4, 10, 15, 20], yticks=range(0, 51, 10), xlabel=r"Age of the anchor, $\tau$")
        ax.grid(axis="y")
        ax.tick_params(labelleft=col == 0)
        if col == 0:
            ax.set_ylabel("Share of questions (%)")
        label(ax, "abc"[col], task)
    keys = [Patch(fc="#c9c9c9", label="training, no noise"), Line2D([], [], color=HOP3, lw=1.0, dashes=(1.4, 1.2), label="training, extended noise"), Patch(fc=ps.AGE, label="test, $N=20$")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.075, 1.01), ncol=3, columnspacing=1.6, handlelength=1.8)

    ax = fig.add_axes([0.09, 0.085, 0.655, 0.36])
    table = pd.read_csv(LAB10 / "posthoc_test_accuracy_by_anchor_age_qa2.csv")
    ax.axvspan(-0.5, 4.5, color="#e4e4e4", zorder=0, lw=0)
    ax.axvline(4.5, color=ps.INK, lw=0.8, zorder=1)
    for gap, color, marker in ((1, "#7cc9bd", "o"), (2, "#35a896", "s"), (3, "#007a6b", "D"), (5, "#00443b", "v")):
        wide = 100 * table[table.gap == gap].pivot(index="seed", columns="anchor age", values="accuracy")
        ax.plot(wide.columns, wide.mean(), color=color, marker=marker, ms=5.2, mew=0.3, lw=1.4, zorder=3, label=f"{gap} empty age{'s' if gap > 1 else ''}")
        ranges(ax, wide.columns, wide, color)
    ax.set(xlim=(-0.5, 9.5), ylim=(0, 104), xticks=range(10), yticks=range(0, 101, 25), xlabel=r"Age of the anchor after the change, $\tau$", ylabel="Test accuracy (%)")
    ax.grid(axis="y")
    ax.text(2, 40, "ages of the anchor\nin training", ha="center", va="center", fontsize=9.5, color=ps.INK_2, linespacing=1.15)
    fig.legend(*ax.get_legend_handles_labels(), title="gap after the anchor", loc="center left", bbox_to_anchor=(0.76, 0.29), title_fontsize=9.5, alignment="left", handlelength=1.8, labelspacing=0.5)
    label(ax, "d", "QA2, 3-hop, no noise", y=1.03)
    save(fig, "fig07_anchor_ages")


def fig08_gap():
    table = pd.read_csv(LAB10 / "posthoc_test_interventions.csv").query("training == 'standard'")
    looks = {"after": {"mfc": ps.AGE, "dashes": (), "ms": 5}, "before": {"mfc": "white", "dashes": (1.2, 1.2), "ms": 6}}
    fig = ps.new_figure(WIDTH, 104)
    ax = fig.add_axes([0, 0.6, 1, 0.4])
    ax.set(xlim=(0, 150), ylim=(0, 41.6))
    ax.axis("off")
    ax.text(0.5, 39, r"$\bf{(a)}$ The same gap at two places", fontsize=10, va="center")
    for x0, title, note, ages, gap in ((1, "normal ages", "", (3, 2, 1, 0), None), (46, "gap just after the anchor", "the anchor gets older", (8, 7, 1, 0), 2), (100, "gap just before the anchor", "the anchor keeps its age", (8, 2, 1, 0), 1)):
        ax.text(x0, 31, title, fontsize=9.8, va="center", weight="bold")
        x = x0
        for slot, age in enumerate(ages):
            if gap == slot:
                ax.add_patch(Rectangle((x, 12), 9, 8, fc="white", ec=ps.RULE, lw=0.8, ls=(0, (2, 1.5))))
                ax.text(x + 4.5, 15.9, "+5", ha="center", va="center", fontsize=9.5, color=ps.INK_2)
                x += 10
            ax.add_patch(Rectangle((x, 12), 8, 8, fc=ps.AGE, ec=ps.AGE, lw=0.6))
            ax.text(x + 4, 15.9, str(age), ha="center", va="center", color="white", fontsize=10.5, weight="bold")
            if slot == 1:
                ax.plot(x + 4, 23.8, marker="D", ms=4.6, color=ps.INK)
            x += 9
        if gap:
            look = looks["after" if gap == 2 else "before"]
            ax.plot([x0, x0 + 10], [5.5] * 2, color=ps.AGE, lw=1.5, dashes=look["dashes"], marker="", zorder=2)
            ax.plot(x0 + 5, 5.5, marker="D", ms=look["ms"], mfc=look["mfc"], mec=ps.AGE, mew=0.9, zorder=3)
            ax.text(x0 + 12.5, 5.5, note, fontsize=9.5, va="center")
        else:
            ax.plot(x0 + 1.2, 5.5, marker="D", ms=4.6, color=ps.INK)
            ax.text(x0 + 4, 5.5, "anchor", fontsize=9.5, va="center")
    axes = fig.subplots(1, 3, sharey=True, gridspec_kw={"left": 0.088, "right": 0.99, "bottom": 0.115, "top": 0.555, "wspace": 0.1})
    for ax, task, letter in zip(axes, TASKS, "bcd"):
        for where, look in looks.items():
            wide = 100 * table[(table.task == task) & (table["where"] == where)].pivot(index="seed", columns="amount", values="accuracy")
            ax.plot(wide.columns, wide.mean(), color=ps.AGE, marker="D", mec=ps.AGE, mew=0.9, lw=1.4, zorder=3, **look)
            ranges(ax, wide.columns, wide, ps.AGE)
        ax.set(xlim=(-0.7, 10.7), ylim=(0, 104), xticks=[0, 1, 2, 3, 5, 10], yticks=range(0, 101, 25), xlabel="Empty ages in the gap")
        ax.grid(axis="y")
        label(ax, letter, task)
    axes[0].set_ylabel("Test accuracy (%)")
    save(fig, "fig08_gap")


def fig09_age_scores():
    data = pd.read_csv(LAB10 / "recency_curves.csv").query("hop == 1 and age <= 30")
    fig = ps.new_figure(WIDTH, 72)
    axes = fig.subplots(1, 3, gridspec_kw={"left": 0.088, "right": 0.985, "bottom": 0.16, "top": 0.8, "wspace": 0.2})
    for ax, task, letter in zip(axes, TASKS, "abc"):
        ax.axvspan(-0.5, 4.5, color="#e4e4e4", lw=0, zorder=0)
        ax.axhline(0, color=ps.RULE, lw=0.7, zorder=1)
        for noise, color, dashes in (("standard", HOP3, ()), ("random_age", ps.HOP3_LIGHT, (4, 1))):
            wide = data[(data.task == task) & (data.training == noise)].pivot(index="age", columns="seed", values="score")
            ax.plot(wide.index, wide, color=color, lw=0.5, alpha=0.75, zorder=2)
            ax.plot(wide.index, wide.mean(axis=1), color=color, lw=1.9, zorder=3, dashes=dashes)
        ax.set(xlim=(-0.5, 30), xticks=[0, 4, 10, 20, 30], xlabel=r"Age, $\tau$")
        ax.yaxis.set_major_locator(ps.plt.MaxNLocator(5, integer=True))
        label(ax, letter, task)
    axes[0].set_ylabel(r"Age score, $\mathbf{u}^1\!\cdot\mathbf{T}_A(\tau)$")
    keys = [Line2D([], [], color=HOP3, lw=1.9, label="no noise"), Line2D([], [], color=ps.HOP3_LIGHT, lw=1.9, dashes=(4, 1), label="extended noise"),
            Line2D([], [], color=ps.INK_2, lw=0.5, label="one seed"), Patch(fc="#e4e4e4", label="ages of the anchor in training")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.075, 1.015), ncol=4, columnspacing=1.4, handlelength=2.0)
    save(fig, "fig09_age_scores")


def fig10_attention():
    e = mp.attention_example("failure")
    n = len(e["sentences"])
    older = next(i for i, s in enumerate(e["sentences"]) if "football" in s and i != e["anchor"])
    fig = ps.new_figure(WIDTH, 86)
    axes = [fig.add_axes([0.368, 0.2, 0.166, 0.62]), fig.add_axes([0.587, 0.2, 0.172, 0.62])]
    for ax, level, letter, title in zip(axes, (0, 20), "ab", ("Normal ages", "Age-only control")):
        cell = e[str(level)]
        for slot in range(n):
            for hop in range(3):
                w = float(cell["weights"][slot][hop])
                ax.add_patch(Rectangle((hop + 0.02, slot + 0.03), 0.96, 0.94, fc=ps.ATTENTION(w), ec="#d9d9d9", lw=0.5))
                if w >= 0.05:
                    ax.text(hop + 0.5, slot + 0.53, f"{w:.2f}", ha="center", va="center", fontsize=9, color="white" if w > 0.5 else ps.INK)
            ax.text(-0.3, slot + 0.53, str(cell["ages"][slot]), ha="center", va="center", fontsize=9.5, color=ps.AGE)
        ax.text(-0.3, -0.045 * n, r"$\tau_i$", ha="center", va="center", fontsize=10.5, color=ps.AGE)
        ax.set(xlim=(0, 3), ylim=(n, 0), yticks=[], xticks=[0.5, 1.5, 2.5])
        ax.set_xticklabels(["hop 1", "hop 2", "hop 3"], fontsize=9.2)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=1.5)
        for side in ax.spines.values():
            side.set_visible(False)
        right = cell["prediction"] == e["answer"]
        ax.text(1.4, 1.065 * n, f"{cell['prediction']} ({'correct' if right else 'wrong'})", ha="center", va="center", fontsize=9.5, weight="normal" if right else "bold")
        label(ax, letter, title, x=-0.17, y=1.115)
    ax = axes[0]
    ax.text(-0.86, 1.065 * n, "predicted answer:", ha="right", va="center", fontsize=9.5, color=ps.INK_2)
    for slot, sentence in enumerate(e["sentences"]):
        role = slot == e["anchor"], slot in e["others"], slot == older
        ax.text(-0.98, slot + 0.53, sentence, ha="right", va="center", fontsize=9.2, weight="bold" if any(role) else "normal", color=ps.INK if any(role) else ps.INK_2)
        if any(role):
            marker, face = (("D", ps.INK), ("D", "white"), ("v", "white"))[role.index(True)]
            ax.plot(-0.72, slot + 0.53, marker=marker, ms=4.6, mfc=face, mec=ps.INK, mew=0.9, clip_on=False)
    fig.text(0.004, 0.945, e["question"], fontsize=10.5, style="italic", va="center")
    keys = [Line2D([], [], ls="", marker="D", ms=4.6, mfc=ps.INK, mec=ps.INK, label="anchor"), Line2D([], [], ls="", marker="D", ms=4.6, mfc="white", mec=ps.INK, mew=0.9, label="other supporting fact"),
            Line2D([], [], ls="", marker="v", ms=5, mfc="white", mec=ps.INK, mew=0.9, label="older event, same object")]
    fig.legend(handles=keys, loc="lower left", bbox_to_anchor=(-0.008, -0.02), ncol=3, handletextpad=0.1, columnspacing=1.0)
    bar = fig.add_axes([0.845, 0.028, 0.11, 0.032])
    for i in range(20):
        bar.add_patch(Rectangle((i / 20, 0), 1 / 20 + 0.004, 1, fc=ps.ATTENTION((i + 0.5) / 20), ec="none"))
    bar.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    bar.spines[["top", "right"]].set_visible(True)
    for x, text, side in ((-0.06, "attention 0", "right"), (1.06, "1", "left")):
        bar.text(x, 0.45, text, ha=side, va="center", fontsize=9, transform=bar.transAxes)
    ax = fig.add_axes([0.853, 0.2, 0.13, 0.62])
    table = pd.read_csv(LAB10 / "attention_by_kind.csv")
    table = table[(table.task == "QA2") & (table.training == "standard") & (table.hop == 1)]
    for kind, marker, face, text, y in (("anchor", "D", ps.INK, "anchor", 92), ("same object", "v", "white", "older\nevent", 40)):
        wide = 100 * table.pivot(index="seed", columns="ages of level", values=kind)
        for seed in wide.index:
            ax.plot([0, 1], wide.loc[seed, [0, 20]], color=ps.RULE, lw=0.8, marker=marker, ms=4.8, mfc=face, mec=ps.INK, mew=0.8)
        ax.text(0.5 if kind == "anchor" else 0.38, y, text, fontsize=9, ha="left" if kind == "anchor" else "center", va="center", linespacing=1.05)
    ax.set(xlim=(-0.3, 1.35), ylim=(0, 102), xticks=[0, 1], yticks=range(0, 101, 25))
    ax.set_xticklabels(["normal", "age-only"], fontsize=9)
    ax.grid(axis="y")
    ax.set_ylabel("Attention, hop 1 (%)", labelpad=1)
    label(ax, "c", "Average", x=-0.36, y=1.115)
    save(fig, "fig10_attention")


def fig11_old_facts():
    table = pd.read_csv(FOLLOW / "unplanned_by_anchor_age.csv").query("model == '3-hop' and task == 'QA2'")
    fig = ps.new_figure(WIDTH, 76)
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"left": 0.088, "right": 0.99, "bottom": 0.155, "top": 0.81, "wspace": 0.08})
    for ax, analysis, letter, title in zip(axes, ("age-only control, N=20", "random question, main group"), "ab", ("Changed ages: age-only control", "Normal ages: another question")):
        for i, (noise, (_, fill)) in enumerate(NOISE.items()):
            wide = 100 * table[(table.analysis == analysis) & (table.training == noise)].pivot(index="seed", columns="anchor_age", values="accuracy")[["0-4", "5-7", "8+"]]
            assert len(wide) == 5
            x = np.arange(3) + (i - 1) * 0.16
            ranges(ax, x, wide, HOP3)
            ax.plot(x, wide.mean(), color=HOP3, lw=1.0, marker="^", ms=6.8, mfc=fill, mec=HOP3, mew=1.0, zorder=4)
        ax.set(xlim=(-0.5, 2.5), ylim=(0, 104), xticks=range(3), yticks=range(0, 101, 25), xlabel=r"Age of the anchor, $\tau$")
        ax.set_xticklabels(["0–4", "5–7", "8 or more"])
        ax.grid(axis="y")
        label(ax, letter, title)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.legend(handles=noise_keys(lw=1.0), loc="upper left", bbox_to_anchor=(0.075, 1.015), ncol=3, columnspacing=2.0, handlelength=2.2)
    save(fig, "fig11_old_facts")


def fig12_hops():
    table = pd.read_csv(LAB09 / "effects.csv").query("level == 20 and training == 'standard' and task == 'QA2'")
    loss = 100 * table[table.model.isin(["2-hop", "3-hop"])].pivot(index="seed", columns="model", values="total_drop")
    first = pd.read_csv(LAB09 / "hypotheses.csv").set_index("hypothesis").loc["H5"]
    row = pd.read_csv(FOLLOW / "draws.csv").set_index("quantity").loc["H5"]
    difference = loss["2-hop"] - loss["3-hop"]
    assert np.allclose(difference, 100 * np.array([float(v) for v in first["values"].split()]), atol=0.011)
    fig = ps.new_figure(WIDTH, 72)
    a, b = fig.subplots(1, 2, gridspec_kw={"left": 0.088, "right": 0.985, "bottom": 0.165, "top": 0.88, "wspace": 0.52, "width_ratios": [1, 1.35]})
    for seed in loss.index:
        a.plot([0, 1], loss.loc[seed], color=ps.INK if seed == 45 else ps.RULE, lw=1.0, zorder=1)
    for x, model in enumerate(loss):
        a.plot([x] * 5, loss[model], ls="", marker=ps.MODELS[model]["marker"], ms=6.4, color=ps.MODELS[model]["color"], zorder=3)
    a.text(1.08, loss.loc[45, "3-hop"], "seed 45", va="center", fontsize=9)
    a.set(xlim=(-0.3, 1.55), ylim=(0, 42), xticks=[0, 1], yticks=range(0, 41, 10), ylabel="Total loss (pp)")
    a.set_xticklabels(["2-hop", "3-hop"], fontsize=9.5)
    a.grid(axis="y")
    label(a, "a", "Each training seed")
    b.plot(difference, [0] * 5, ls="", marker="o", ms=5, mfc="white", mec=ps.INK, mew=0.9, zorder=3)
    rows = [("training seeds", first.seed_low, first.seed_high, first["mean"], True), ("test stories", first.story_low, first.story_high, first["mean"], True), ("seeds, 20 new draws", row.seed_low, row.seed_high, row["mean"], False)]
    for y, (_, low, high, mean, planned) in enumerate(rows, 1):
        b.plot([100 * low, 100 * high], [y, y], color=ps.INK, lw=2.4 if planned else 1.2, solid_capstyle="butt")
        b.plot(100 * mean, y, marker="D", ms=5.6, mfc=ps.INK if planned else "white", mec=ps.INK, mew=0.9, zorder=3)
    b.axvline(0, color=ps.INK, lw=0.8, zorder=0)
    b.axvline(5, color=ps.INK, lw=1.1, dashes=(1.6, 1.2), zorder=0)
    b.set(xlim=(-4, 15), ylim=(3.6, -0.6), yticks=range(4), xticks=[0, 5, 10, 15], xlabel="Loss of 2-hop minus loss of 3-hop (pp)")
    b.set_yticklabels(["five seeds"] + [r[0] for r in rows], fontsize=9.5)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.grid(axis="x")
    label(b, "b", "Difference")
    save(fig, "fig12_hops")


def fig13_questions():
    each = pd.read_csv(FOLLOW / "questions_each_seed.csv")
    order = [("QA1", "3-hop", "standard"), ("QA2", "2-hop", "standard"), ("QA2", "3-hop", "standard"), ("QA2", "3-hop", "original_rn"), ("QA2", "3-hop", "random_age"), ("QA3", "3-hop", "standard"), ("QA3", "3-hop", "random_age")]
    fig = ps.new_figure(WIDTH, 84)
    ax = fig.add_axes([0.305, 0.14, 0.675, 0.75])
    for y, (task, model, noise) in enumerate(order):
        look = ps.MODELS[model]
        ax.text(-0.075, y, f"{task}  {model}, {NOISE[noise][0]}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5)
        ax.plot(-0.04, y, transform=ax.get_yaxis_transform(), marker=look["marker"], ms=5.8, color=look["color"], clip_on=False)
        runs = each[(each.task == task) & (each.model == model) & (each.training == noise)]
        assert len(runs) == 5
        for column, dy, face in (("follows_new", -0.14, ps.INK), ("keeps_old", 0.18, "white")):
            v = 100 * runs[column]
            ax.plot([v.min(), v.max()], [y + dy] * 2, color=ps.INK_2, lw=1.3, zorder=2)
            ax.plot(v.mean(), y + dy, marker="D", ms=5.2, mfc=face, mec=ps.INK, mew=0.9, zorder=3)
        if y in (0, 4):
            ax.axhline(y + 0.5, color=ps.GRID, lw=0.9, zorder=0)
    ax.axvline(50, color=ps.INK, lw=1.1, dashes=(1.6, 1.2), zorder=1)
    ax.set(xlim=(-2, 102), ylim=(6.55, -0.55), yticks=[], xticks=range(0, 101, 25), xlabel="Share of the informative new questions (%)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    keys = [Line2D([], [], color=ps.INK_2, marker="D", ms=5.2, mfc=ps.INK, mec=ps.INK, lw=1.3, label="gives the new answer"), Line2D([], [], color=ps.INK_2, marker="D", ms=5.2, mfc="white", mec=ps.INK, lw=1.3, label="keeps the old answer")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.29, 1.012), ncol=2, columnspacing=2, handlelength=2)
    save(fig, "fig13_questions")


def supplement():
    """The complete figures of the long manuscript with the names of the article. Their code is read, not changed."""
    names = (("extended-RN", "extended noise"), ("original RN", "original noise"), ("no-RN", "no noise"))
    folder = HERE / "supplement"
    folder.mkdir(exist_ok=True)
    space = {"__name__": "supplement", "__file__": str(PAPER / "make_figures.py")}
    pilots = {"__name__": "pilots", "__file__": str(PAPER / "make_pilots.py")}
    trainings, ps.TRAININGS = ps.TRAININGS, {"standard": "no noise", "random_age": "extended noise"}
    normal, ps.save = ps.save, lambda fig, name, _: fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    ps.set_style()
    for target, file in ((pilots, "make_pilots.py"), (space, "make_figures.py")):
        code = (PAPER / file).read_text(encoding="utf-8")
        for a, b in names:
            code = code.replace(a, b)
        code = code.replace('gridspec_kw={"left": 0.17, "right": 0.99', 'gridspec_kw={"left": 0.215, "right": 0.99')  # longer names
        exec(compile(code, file, "exec"), target)
    space["mp"] = type("Pilots", (), {k: staticmethod(v) if callable(v) else v for k, v in pilots.items() if not k.startswith("__")})
    for name in ("fig04_hypotheses", "fig06_accuracy", "fig07_contrasts", "fig10_gap", "fig14_draws", "fig15_questions", "figA1_training", "figA3_data", "figA4_recency_all", "figA6_attention_success", "figA7_development", "figA8_errors", "figA9_anchor_followup"):
        space[name]()
        ps.plt.close("all")
        print("supplement", name)
    ps.TRAININGS, ps.save = trainings, normal


if __name__ == "__main__":
    set_style()
    for name, draw in list(globals().items()):
        if name.startswith("fig") and callable(draw):
            draw()
            print(name)
    supplement()
