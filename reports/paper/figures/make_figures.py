"""All figures of the paper. Reads saved tables only: no dataset, no checkpoint, no training.

python reports/paper/figures/make_figures.py            all figures
python reports/paper/figures/make_figures.py fig05 figA3     some of them

FIGURES.md gives the caption, the data and the status of each figure.
"""
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

import make_pilots as mp
import paperstyle as ps

MAIN, APPENDIX = mp.HERE / "main", mp.HERE / "appendix"
LAB09, LAB10, LAB11 = (mp.ROOT / "experiments" / f for f in ("lab09", "lab10/results", "lab11/results"))
DATA = mp.HERE / "data"
TASKS, SEEDS = ["QA1", "QA2", "QA3"], [42, 43, 44, 45, 46]
HOP3 = ps.MODELS["3-hop"]["color"]
RN = {"standard": {"color": HOP3, "lw": 1.3}, "random_age": {"color": ps.HOP3_LIGHT, "lw": 1.3}}  # only when both share a panel


def range_bars(ax, x, wide, color, zorder=2.9):
    """Smallest to largest seed. Rows of ``wide``: seeds."""
    ax.vlines(x, wide.min(), wide.max(), color=color, lw=0.7, zorder=zorder)


def row_name(ax, training, x):
    ax.text(x, 0.5, ps.TRAININGS[training], transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=8.5, weight="bold")


# ================================================================ main text
def fig01_age_only_control():
    e = pd.read_json(DATA / "control_example.json", typ="series")
    n, longer, clean = len(e.ids), e.ids, e.clean_ids
    fig = ps.new_figure(ps.SINGLE, 80)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 77), ylim=(-3, 77))
    ax.axis("off")
    columns = {"clean": 45, "age-only\ncontrol": 57, "distractors\nadded": 70.2}
    ax.text(1, 72.5, e.question, style="italic", va="center", fontsize=8.5)
    for (text, x) in columns.items():
        ax.text(x, 70.3, text, ha="center", va="center", fontsize=7.5, linespacing=0.95)
    ax.text(37.3, 66.2, r"age $\tau_i$", color=ps.AGE, fontsize=7.5, ha="right", va="center")
    for slot, (sentence, name) in enumerate(zip(e.sentences, longer)):
        y = 59.6 - 5.4 * slot
        extra = name.startswith("d")
        support = slot == e.anchor or slot in e.others
        ax.text(37.3, y + 2.3, sentence, ha="right", va="center", fontsize=7.5,
                color=ps.CONTENT if extra else ps.INK, style="italic" if extra else "normal", weight="bold" if support else "normal")
        if support:
            ax.plot(39.3, y + 2.3, marker="D", ms=3.2, mfc=ps.INK if slot == e.anchor else "white", mec=ps.INK, mew=0.7)
        shifted = n - 1 - slot
        for x, age in zip(columns.values(), (None if extra else len(clean) - 1 - clean.index(name), None if extra else shifted, shifted)):
            if age is None:
                ax.text(x, y + 2.3, "–", ha="center", va="center", color=ps.RULE)
            else:
                new = extra and x == columns["distractors\nadded"]
                ax.add_patch(Rectangle((x - 3.4, y), 6.8, 4.5, fc="white" if new else ps.AGE, ec=ps.CONTENT if new else ps.AGE,
                                       hatch="/////" if new else None, lw=0.7))
                ax.text(x, y + 2.1, str(age), ha="center", va="center", fontsize=8, color=ps.INK if new else "white",
                        bbox={"fc": "white", "ec": "none", "pad": 0.8} if new else None)
    base = 59.6 - 5.4 * (n - 1) - 2
    xs = list(columns.values())
    for left, right, color, text in ((xs[0], xs[1], ps.AGE, "age\ncontrast"), (xs[1], xs[2], ps.CONTENT, "content\ncontrast")):
        ax.plot([left + 0.6, left + 0.6, right - 0.6, right - 0.6], [base, base - 1.6, base - 1.6, base], color=color, lw=1.1, solid_joinstyle="miter")
        ax.text((left + right) / 2, base - 2.6, text, color=color, ha="center", va="top", fontsize=7.5, linespacing=0.95)
    for y, face, text in ((base - 2.9, ps.INK, "anchor supporting fact"), (base - 6.9, "white", "other supporting fact")):
        ax.plot(2.2, y, marker="D", ms=3.2, mfc=face, mec=ps.INK, mew=0.7)
        ax.text(4.4, y, text, va="center", fontsize=7.5)
    ax.text(1.2, base - 10.9, "italic: distractor", va="center", fontsize=7.5, style="italic", color=ps.CONTENT)
    ax.text(1.2, base - 14.7, "dash (–): no such entry in the memory", va="center", fontsize=7.5)
    ps.save(fig, "fig01_age_only_control", MAIN)
    return fig


def fig02_architecture():
    return mp.architecture("fig02_architecture", MAIN)


def fig03_pipeline():
    fig = ps.new_figure(ps.DOUBLE, 73)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 160), ylim=(0, 73))
    ax.axis("off")
    stages = [(18, 18, "Labs 01–06", "data, model,\ntraining loop"), (38, 16.5, "Lab 07", "baselines,\nclean stories"),
              (56.5, 20.5, "Lab 08", "distractors,\nage-only control"), (82, 18, "Lab 09", "85 final runs,\nformal test"),
              (102, 16.5, "Lab 10", "why ages\nmatter"), (120.5, 16.5, "Lab 11", "statistics,\nsensitivity"), (142, 17.5, "Lab 12", "original RN,\nnew draws")]
    centers = [x + w / 2 for x, w, *_ in stages]
    for (x, w, name, text), after in zip(stages, stages[1:] + [None]):
        mp.box(ax, x, 53, w, 15.5)
        ax.text(x + w / 2, 65.3, name, ha="center", va="center", fontsize=8, weight="bold")
        ax.text(x + w / 2, 58, text, ha="center", va="center", fontsize=7.5, linespacing=1.05)
        if after:
            mp.arrow(ax, (x + w, 60.7), (after[0], 60.7))

    # which questions were used
    ax.text(1, 47.8, "Questions used", fontsize=8, weight="bold", va="center")
    used = {"training": (1, 1, 1, 1, 1, 0, 1), "validation": (1, 1, 1, 1, 1, 0, 1), "test": (0.5, 0, 0, 1, 1, 1, 1)}
    for row, (split, marks) in enumerate(used.items()):
        y = 42.4 - 4.7 * row
        ax.text(1, y, split, va="center", fontsize=8)
        ax.plot([18, 159.5], [y, y], color=ps.GRID, lw=0.5, zorder=0)
        for x, mark in zip(centers, marks):
            ax.plot(x, y, marker="o", ms=4.6, mfc=ps.INK if mark == 1 else "white", mec=ps.INK if mark else ps.RULE, mew=0.7)
            if mark == 0.5:  # Lab 01 counted the stories and sentences of the test files
                ax.text(x, y - 2.9, "descriptive statistics", fontsize=7.5, ha="center", va="center")

    # status of the results
    ax.text(1, 21.3, "Status of\nthe results", fontsize=8, weight="bold", va="center", linespacing=1.05)
    def status(x, w, y, h, text, face="white", color=ps.INK, weight="normal", dashed=False):
        ax.add_patch(Rectangle((x, y), w, h, fc=face, ec=ps.INK_2, lw=0.7, ls=(0, (3, 2)) if dashed else "-"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color=color, weight=weight, linespacing=1.05)
    status(18, 59, 17.6, 9.4, "development: model and training choices\nmade on validation questions; no claim", dashed=True)
    status(82, 18, 22.6, 4.4, "confirmatory", face="#3a3a3a", color="white", weight="bold")
    status(82, 18, 17.6, 4.4, "exploratory", face="#d5d5d5")
    status(102, 16.5, 17.6, 9.4, "post-hoc")
    status(120.5, 16.5, 22.6, 4.4, "confirmatory", face="#3a3a3a", color="white", weight="bold")
    status(120.5, 16.5, 17.6, 4.4, "post-hoc")
    status(142, 17.5, 22.6, 4.4, "follow-up", face="#8f8f8f", color="white", weight="bold")
    status(142, 17.5, 17.6, 4.4, "post-hoc")

    # events
    for x in (79.5, 139.5):
        ax.plot([x, x], [13.6, 71.5], color=ps.INK, lw=1.3)
    ax.text(80, 9.6, "protocol frozen:\nhypotheses, minimum\neffects, rules", ha="right", va="top", fontsize=7.5, linespacing=1.05)
    ax.text(80, 11.3, "66c95f6, a1bee59", ha="right", va="center", fontsize=7.5, color=ps.INK_2)
    for x, commit, text in ((91, "8f33316", "first formal\ntest after the\nfreeze"), (110.25, "8e702a4", "7 claims, then\none check on\ntest questions"),
                            (128.75, "a6c78c8", "same verdicts\ncomputed\nagain"), (150.75, "f205c18", "follow-up rules\nfrozen before\nthe runs")):
        ax.plot([x, x], [13.0, 17.6], color=ps.INK_2, lw=0.7)
        ax.text(x, 11.3, commit, ha="center", va="center", fontsize=7.5, color=ps.INK_2)
        ax.text(x, 9.6, text, ha="center", va="top", fontsize=7.5, linespacing=1.05)
    ax.text(1, 11.3, "Commits", fontsize=8, weight="bold", va="center")
    ps.save(fig, "fig03_pipeline", MAIN)
    return fig


NAMES = {"P": "Content contrast, 3-hop, QA2", "H1a": "Clean accuracy, 3-hop − 1-hop, QA2", "H1b": "Clean accuracy, 3-hop − 1-hop, QA3",
         "H2a": "Total drop, 3-hop, QA2", "H2b": "Total drop, 3-hop, QA3", "H3": "Age contrast, 3-hop, QA1 − QA2",
         "H4a": "extended-RN − no-RN, 3-hop, QA1", "H4b": "extended-RN − no-RN, 3-hop, QA2", "H4c": "extended-RN − no-RN, 3-hop, QA3",
         "H5": "Total drop, 2-hop − 3-hop, QA2"}


def fig04_hypotheses():
    table = pd.read_csv(LAB09 / "hypotheses.csv").set_index("hypothesis")
    fig = ps.new_figure(ps.DOUBLE, 86)
    ax = fig.add_axes([0.345, 0.115, 0.505, 0.805])
    order = list(NAMES)
    ys = {name: -i - (0.5 if i else 0) for i, name in enumerate(order)}
    for name, row in table.iterrows():
        y, p = ys[name], 100
        ax.plot([row.predicted_minimum * p] * 2, [y - 0.36, y + 0.36], color=ps.INK, lw=1.1, dashes=(1.6, 1.0), zorder=2)
        ax.plot([row.story_low * p, row.story_high * p], [y, y], color="#c4c4c4", lw=5, solid_capstyle="butt", zorder=1)
        ax.plot([row.seed_low * p, row.seed_high * p], [y, y], color=ps.INK, lw=1.1, zorder=3, marker="|", ms=5, mew=1.0)
        values = [float(v) * p for v in row["values"].split()]
        ax.plot(values, [y - 0.27] * 5, ls="", marker="o", ms=2.6, mfc="white", mec=ps.INK_2, mew=0.6, zorder=4)
        ax.plot(row["mean"] * p, y, marker="D", ms=4, color=ps.INK, zorder=5)
        main = name == "P"
        ax.text(-0.675, y, name, transform=ax.get_yaxis_transform(), va="center", fontsize=8, weight="bold")
        ax.text(-0.597, y, NAMES[name], transform=ax.get_yaxis_transform(), va="center", fontsize=8, weight="bold" if main else "normal")
        ax.text(1.02, y, row.verdict, transform=ax.get_yaxis_transform(), va="center", fontsize=8,
                weight="normal" if row.verdict == "supported" else "bold")
    ax.axvline(0, color=ps.RULE, lw=0.8, zorder=0)
    ax.axhline(-0.75, xmin=-0.68, xmax=1.3, color=ps.RULE, lw=0.6, clip_on=False)
    ax.set(xlim=(-3, 66), ylim=(min(ys.values()) - 0.6, 0.55), yticks=[], xlabel="Difference (pp)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    keys = [Line2D([], [], ls="", marker="D", ms=4, color=ps.INK, label="mean"),
            Line2D([], [], color=ps.INK, lw=1.1, marker="|", ms=5, label="95% interval, seeds"),
            Line2D([], [], color="#c4c4c4", lw=5, label="95% interval, stories"),
            Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec=ps.INK_2, mew=0.6, label="one seed"),
            Line2D([], [], color=ps.INK, lw=1.1, dashes=(1.6, 1.0), label="predicted minimum")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.0, 1.01), ncol=5, columnspacing=1.6, handlelength=1.8)
    ps.save(fig, "fig04_hypotheses", MAIN)
    return fig


def fig05_primary():
    seeds = pd.read_csv(LAB11 / "three_hop_parts_by_seed.csv").query("task == 'QA2' and training == 'standard'").set_index("seed").content
    three = pd.read_csv(LAB11 / "posthoc_P_three_intervals.csv")
    without = pd.read_csv(LAB11 / "posthoc_P_without_one_seed.csv")
    mean = seeds.mean()
    fig = ps.new_figure(ps.SINGLE, 88)
    grid = fig.add_gridspec(2, 1, left=0.345, right=0.985, bottom=0.115, top=0.935, height_ratios=[5, 8.4], hspace=0.2)
    top, low = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    for i, (seed, value) in enumerate(seeds.items()):
        top.plot([0, value], [-i, -i], color=ps.CONTENT, lw=0.8)
        top.plot(value, -i, marker="^", ms=4.6, color=HOP3)
        top.text(value + 0.55, -i, f"{value:.1f}", va="center", fontsize=7.5, bbox={"fc": "white", "ec": "none", "pad": 0.6})
    top.set(yticks=[-i for i in range(5)], ylim=(-4.6, 0.6))
    top.set_yticklabels([f"seed {s}" for s in seeds.index], fontsize=8)
    lines = [("seeds", three.low[0], three.high[0], mean, True), ("stories", three.low[1], three.high[1], mean, True),
             ("seeds and stories", three.low[2], three.high[2], mean, False)]
    lines += [(f"without seed {int(r['without seed'])}", r.low, r.high, r["mean"], False) for _, r in without.iterrows()]
    for i, (name, a, b, m, frozen) in enumerate(lines):
        y = -i - (0.7 if i > 1 else 0)
        low.plot([a, b], [y, y], color=ps.INK if frozen else ps.RULE, lw=2.2 if frozen else 1.1, solid_capstyle="butt")
        low.plot(m, y, marker="D", ms=4, mfc=ps.INK if frozen else "white", mec=ps.INK, mew=0.7)
        low.text(-0.03, y, name, transform=low.get_yaxis_transform(), ha="right", va="center", fontsize=8)
    low.text(12.9, -0.5, "frozen", ha="right", va="center", fontsize=7.5, weight="bold")
    low.text(12.9, -2.15, "post-hoc", ha="right", va="center", fontsize=7.5, color=ps.INK_2, weight="bold")
    low.axhline(-1.35, color=ps.GRID, lw=0.6)
    low.set(yticks=[], ylim=(-8.3, 0.6), xlabel="Content contrast (pp)")
    for ax, letter, title in ((top, "a", "Each seed"), (low, "b", "95% intervals of the mean")):
        ax.set_xlim(-1.7, 13)
        ax.set_xticks([0, 5, 10])
        ax.axvline(0, color=ps.RULE, lw=0.8, zorder=0)
        ax.axvline(5, color=ps.INK, lw=0.9, dashes=(1.6, 1.0), zorder=0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ps.panel_label(ax, letter, title, x=-0.52, y=1.02)
    top.tick_params(labelbottom=False)
    top.text(5.25, 0.63, "predicted minimum", fontsize=7.5, va="bottom")
    ps.save(fig, "fig05_primary", MAIN)
    return fig


def fig06_accuracy():
    return mp.accuracy("fig06_accuracy", MAIN)


def fig07_contrasts():
    table = pd.read_csv(LAB09 / "effects.csv").query("level == 20")
    rows = [("QA1", "1-hop"), ("QA1", "3-hop"), ("QA2", "2-hop"), ("QA2", "3-hop"), ("QA3", "3-hop"), None, ("QA2", "1-hop"), ("QA3", "1-hop")]
    fig = ps.new_figure(ps.DOUBLE, 92)
    axes = fig.subplots(1, 2, sharex=True, gridspec_kw={"left": 0.125, "right": 0.99, "bottom": 0.105, "top": 0.87, "wspace": 0.06})
    for ax, training, letter in zip(axes, ps.TRAININGS, "ab"):
        y = 0
        for row in rows:
            if row is None:
                ax.axhline(y + 0.27, color=ps.RULE, lw=0.6)
                ax.text(35.7, y + 0.02, "task not learned", ha="right", va="center", fontsize=7.5, color=ps.INK_2, style="italic")
                y -= 0.5
                continue
            task, model = row
            runs = table[(table.task == task) & (table.model == model) & (table.training == training)]
            for part, dy, color, hatch in (("age_part", 0.2, ps.AGE, None), ("content_part", -0.2, ps.CONTENT, "//////")):
                values = 100 * runs[part].to_numpy()
                m = values.mean()
                ax.barh(y + dy, m, height=0.34, fc="white" if hatch else color, ec=color, hatch=hatch, lw=0.7, zorder=2)
                ax.plot(values, y + dy + np.linspace(-0.1, 0.1, 5), ls="", marker="o", ms=2.7, mfc="white", mec=ps.INK, mew=0.6, zorder=4)
                bold = (task, model, training, part) == ("QA2", "3-hop", "standard", "content_part")
                ax.text(max(values.max(), 0) + 0.9, y + dy, f"{m:.1f}".replace("-", "−") + (" (P)" if bold else ""), va="center", fontsize=7.5,
                        weight="bold" if bold else "normal")
            if training == "standard":
                look = ps.MODELS[model]
                ax.text(-6.6, y, f"{task}  {model}", ha="right", va="center", fontsize=8)
                ax.plot(-5.4, y, marker=look["marker"], ms=4.4, color=look["color"], clip_on=False)
            y -= 1
        ax.axvline(0, color=ps.INK, lw=0.7, zorder=3)
        ax.set(xlim=(-4.2, 36), ylim=(y + 0.45, 0.55), yticks=[], xlabel="Loss of accuracy at $N=20$ (pp)")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ps.panel_label(ax, letter, ps.TRAININGS[training], y=1.01)
    keys = [Patch(fc=ps.AGE, ec=ps.AGE, label="age contrast (clean − age-only)"),
            Patch(fc="white", ec=ps.CONTENT, hatch="//////", label="content contrast (age-only − distractors)"),
            Line2D([], [], ls="", marker="o", ms=2.7, mfc="white", mec=ps.INK, mew=0.6, label="one seed")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.115, 1.01), ncol=3, columnspacing=1.6, handlelength=1.8)
    ps.save(fig, "fig07_contrasts", MAIN)
    return fig


def fig08_mitigation():
    data = pd.read_csv(LAB09 / "results_test.csv").query("model == '3-hop' and condition == 'distractors'")
    fig = ps.new_figure(ps.SINGLE, 62)
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"left": 0.165, "right": 0.995, "bottom": 0.2, "top": 0.9, "wspace": 0.07})
    for ax, level, letter in zip(axes, (0, 20), "ab"):
        for i, task in enumerate(TASKS):
            wide = data[(data.task == task) & (data.level == level)].pivot(index="seed", columns="training", values="accuracy")
            for seed in SEEDS:
                ax.plot([i - 0.24, i + 0.24], wide.loc[seed, ["standard", "random_age"]], color=ps.RULE, lw=0.6, zorder=2)
            ax.plot([i - 0.24] * 5, wide.standard, ls="", marker="^", ms=4, mfc="white", mec=HOP3, mew=0.8, zorder=3)
            ax.plot([i + 0.24] * 5, wide.random_age, ls="", marker="^", ms=4, color=HOP3, mew=0.3, zorder=3)
            gain = 100 * (wide.random_age - wide.standard).mean()
            ax.text(i, wide.to_numpy().min() - (0.15 if (task, level) == ("QA2", 20) else 0.075), f"{gain:+.1f} pp".replace("-", "−"), ha="center", va="center", fontsize=7.5)
        ax.set(xlim=(-0.55, 2.55), ylim=(0, 1.04), xticks=range(3), yticks=np.arange(0, 1.1, 0.25))
        ax.set_xticklabels(TASKS, fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y")
        ps.panel_label(ax, letter, "Clean stories" if level == 0 else "$N=20$ distractors")
    axes[0].set_ylabel("Test accuracy, 3-hop")
    keys = [Line2D([], [], ls="", marker="^", ms=4, mfc="white", mec=HOP3, mew=0.8, label="no-RN"),
            Line2D([], [], ls="", marker="^", ms=4, color=HOP3, label="extended-RN"),
            Line2D([], [], color=ps.RULE, lw=0.6, label="same seed")]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(0.56, -0.025), ncol=3, columnspacing=1.2, handlelength=1.3, handletextpad=0.4)
    ps.save(fig, "fig08_mitigation", MAIN)
    return fig


def fig09_anchor_ages():
    ages = pd.read_csv(DATA / "anchor_ages.csv")
    fig = ps.new_figure(ps.DOUBLE, 64)
    grid = fig.add_gridspec(1, 5, left=0.073, right=0.992, bottom=0.155, top=0.8, width_ratios=[1, 1, 1, 0.2, 1.42], wspace=0.12)
    x = np.arange(25)
    for col, task in enumerate(TASKS):
        ax = fig.add_subplot(grid[col])
        share = {s: g.set_index("age").questions.reindex(x, fill_value=0) / g.questions.sum() for s, g in ages[ages.task == task].groupby("source")}
        ax.bar(x, share["training, no-RN"], width=0.92, color="#c9c9c9", zorder=2)
        ax.step(np.r_[-0.5, x + 0.5], np.r_[share["training, extended-RN"][0], share["training, extended-RN"]], where="pre", color=HOP3, lw=0.8, dashes=(1.4, 1.2), zorder=3)
        ax.bar(x, share["test, N=20"], width=0.42, color=ps.AGE, zorder=4)
        ax.axvline(4.5, color=ps.INK, lw=0.7, zorder=1)
        beyond = share["test, N=20"][5:].sum()
        ax.text(6, 0.21, f"{100 * beyond:.0f}% of the\nquestions: anchor\nolder than age 4", fontsize=7.5, color=ps.AGE, va="center", linespacing=1.1)
        ax.set(xlim=(-0.8, 24.5), ylim=(0, 0.5), xticks=[0, 4, 10, 15, 20], yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.grid(axis="y")
        ax.tick_params(labelleft=col == 0)
        ax.set_xlabel(r"Age of the anchor, $\tau$")
        if col == 0:
            ax.set_ylabel("Share of questions")
        ps.panel_label(ax, "abc"[col], task)

    ax = fig.add_subplot(grid[4])
    table = pd.read_csv(LAB10 / "posthoc_test_accuracy_by_anchor_age_qa2.csv")
    ax.axvspan(-0.5, 4.5, color="#e4e4e4", zorder=0, lw=0)
    ax.axvline(4.5, color=ps.INK, lw=0.7, zorder=1)
    for gap, color, marker in ((1, "#7cc9bd", "o"), (2, "#35a896", "s"), (3, "#007a6b", "D"), (5, "#00443b", "v")):
        wide = table[table.gap == gap].pivot(index="seed", columns="anchor age", values="accuracy")
        ax.plot(wide.columns, wide.mean(), color=color, marker=marker, ms=3.4, mew=0.3, lw=1.1, zorder=3, label=f"+{gap}")
        range_bars(ax, wide.columns, wide, color)
    ax.set(xlim=(-0.5, 9.5), ylim=(0, 1.04), xticks=range(10), yticks=np.arange(0, 1.1, 0.25), xlabel=r"Age of the anchor after the change, $\tau$")
    ax.set_ylabel("Test accuracy", labelpad=2)
    ax.grid(axis="y")
    ax.text(2, 0.68, "ages of the\nanchor in\ntraining", ha="center", va="center", fontsize=7.5, color=ps.INK_2, linespacing=1.1)
    # each line has the same five groups of questions: clean age 0 to 4, from left to right
    sizes = table.groupby(["gap", "anchor age"]).questions.agg(["min", "max"])
    groups = [sizes.loc[gap, "max"].tolist() for gap in (1, 2, 3, 5)]
    assert (sizes["min"] == sizes["max"]).all() and all(g == groups[0] for g in groups) and sum(groups[0]) == 1000
    a, b_, c, d, e = groups[0]
    ax.text(2, 0.24, f"questions per\npoint, each line:\n{a}, {b_}, {c},\n{d}, {e}", ha="center", va="center", fontsize=7.5, linespacing=1.1)
    ax.legend(title="empty ages added", title_fontsize=7.5, loc="lower right", bbox_to_anchor=(1.03, -0.01), ncol=2, fontsize=7.5, handlelength=1.1,
              columnspacing=0.8, handletextpad=0.4, borderpad=0.1, frameon=True, edgecolor="none", framealpha=1)
    ps.panel_label(ax, "d", "QA2, 3-hop no-RN")
    keys = [Patch(fc="#c9c9c9", label="training, no-RN"), Line2D([], [], color=HOP3, lw=0.8, dashes=(1.4, 1.2), label="training, extended-RN"),
            Patch(fc=ps.AGE, label="test, $N=20$")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.06, 1.015), ncol=3, columnspacing=1.4, handlelength=1.8)
    ps.save(fig, "fig09_anchor_ages", MAIN)
    return fig


GAPS = {"after": {"mfc": ps.AGE, "dashes": (), "ms": 3.6}, "before": {"mfc": "white", "dashes": (1.2, 1.2), "ms": 4.2}}


def gap_figure(table, name, folder, ylabel):
    fig = ps.new_figure(ps.DOUBLE, 86)
    grid = fig.add_gridspec(2, 3, left=0.365, right=0.995, bottom=0.115, top=0.93, wspace=0.1, hspace=0.22, height_ratios=[1.45, 1])
    for row, training in enumerate(ps.TRAININGS):
        for col, task in enumerate(TASKS):
            ax = fig.add_subplot(grid[row, col])
            for where, look in GAPS.items():
                wide = table[(table.task == task) & (table.training == training) & (table["where"] == where)].pivot(index="seed", columns="amount", values="accuracy")
                ax.plot(wide.columns, wide.mean(), color=ps.AGE, marker="D", mec=ps.AGE, mew=0.7, lw=1.2, zorder=3, **look)
                range_bars(ax, wide.columns, wide, ps.AGE)
            ax.set(xlim=(-0.6, 10.7), ylim=(0, 1.05), xticks=[0, 1, 2, 3, 5, 10], yticks=np.arange(0, 1.1, 0.25))
            ax.grid(axis="y")
            ax.tick_params(labelleft=col == 0, labelbottom=row == 1)
            ps.panel_label(ax, "bcdefg"[3 * row + col], task)
            if col == 0:
                ax.set_ylabel(ylabel)
                row_name(ax, training, -0.46)
            if row == 1:
                ax.set_xlabel("Empty ages added")
    # what the change does, with a gap of 5
    ax = fig.add_axes([0, 0, 0.30, 1])
    ax.set(xlim=(0, 48), ylim=(0, 86))
    ax.axis("off")
    ax.text(1, 82.2, r"$\bf{(a)}$ Same gap, two places", fontsize=8.5, va="center")
    for y, title, ages, gap in ((63.5, "normal ages", (3, 2, 1, 0), None), (41, "gap of 5 just after the anchor", (8, 7, 1, 0), 2), (18.5, "gap of 5 just before the anchor", (8, 2, 1, 0), 1)):
        ax.text(1, y + 11, title, fontsize=8, va="center")
        if gap:
            look = GAPS["after" if gap == 2 else "before"]
            ax.plot([1, 9], [y - 5.6] * 2, color=ps.AGE, lw=1.2, dashes=look["dashes"], marker="", zorder=2)
            ax.plot(5, y - 5.6, marker="D", ms=look["ms"], mfc=look["mfc"], mec=ps.AGE, mew=0.7, zorder=3)
            ax.text(11, y - 5.6, "anchor gets older" if gap == 2 else "anchor keeps its age", fontsize=7.5, va="center")
        x = 1
        for slot, age in enumerate(ages):
            if gap == slot:
                ax.add_patch(Rectangle((x, y), 8, 6.4, fc="white", ec=ps.RULE, lw=0.6, ls=(0, (2, 1.5))))
                ax.text(x + 4, y + 3.1, "+5", ha="center", va="center", fontsize=7.5, color=ps.INK_2)
                x += 8.7
            ax.add_patch(Rectangle((x, y), 6.4, 6.4, fc=ps.AGE, ec=ps.AGE, lw=0.6))
            ax.text(x + 3.2, y + 3.0, str(age), ha="center", va="center", color="white", fontsize=8)
            if slot == 1:
                ax.plot(x + 3.2, y + 8.2, marker="D", ms=3.4, color=ps.INK)
            x += 7.1
    ax.plot(2.5, 4.2, marker="D", ms=3.4, color=ps.INK)
    ax.text(5, 4.2, "anchor supporting fact", fontsize=7.5, va="center")
    ps.save(fig, name, folder)
    return fig


def fig10_gap():
    return gap_figure(pd.read_csv(LAB10 / "posthoc_test_interventions.csv"), "fig10_gap", MAIN, "Test accuracy, 3-hop")


def recency(ax, data, task, hop):
    ax.axvspan(-0.5, 4.5, color="#e4e4e4", lw=0, zorder=0)
    ax.axhline(0, color=ps.RULE, lw=0.6, zorder=1)
    for training, look in RN.items():
        wide = data[(data.task == task) & (data.hop == hop) & (data.training == training) & (data.age <= 30)].pivot(index="age", columns="seed", values="score")
        ax.plot(wide.index, wide, color=look["color"], lw=0.4, alpha=0.75, zorder=2)
        ax.plot(wide.index, wide.mean(axis=1), color=look["color"], lw=1.5, zorder=3, dashes=() if training == "standard" else (4, 1))
    ax.set(xlim=(-0.5, 30), xticks=[0, 4, 10, 20, 30])
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))


RECENCY_KEYS = [Line2D([], [], color=HOP3, lw=1.5, label="no-RN"), Line2D([], [], color=ps.HOP3_LIGHT, lw=1.5, dashes=(4, 1), label="extended-RN"),
                Line2D([], [], color=ps.INK_2, lw=0.4, label="one seed"), Patch(fc="#e4e4e4", label="ages of the anchor in training, no-RN")]


def fig11_recency():
    data = pd.read_csv(LAB10 / "recency_curves.csv")
    fig = ps.new_figure(ps.DOUBLE, 60)
    axes = fig.subplots(1, 3, gridspec_kw={"left": 0.075, "right": 0.985, "bottom": 0.165, "top": 0.8, "wspace": 0.16})
    for ax, task, letter in zip(axes, TASKS, "abc"):
        recency(ax, data, task, 1)
        ax.set_xlabel(r"Age, $\tau$")
        ps.panel_label(ax, letter, task)
    axes[0].set_ylabel(r"Score of an age, hop 1: $\overline{\mathbf{u}^1\!\cdot\mathbf{T}_A(\tau)}$")
    fig.legend(handles=RECENCY_KEYS, loc="upper left", bbox_to_anchor=(0.065, 1.015), ncol=4, columnspacing=1.5, handlelength=2.2)
    ps.save(fig, "fig11_recency", MAIN)
    return fig


def fig12_attention():
    return mp.attention("failure", None, "fig12_attention", MAIN)[0]


# ---------------------------------------------------------------- follow-up experiments (Lab 12.8)
FOLLOW = mp.ROOT / "experiments/lab12_followup"
THREE = {"standard": ("no-RN", "white"), "original_rn": ("original RN", ps.HOP3_LIGHT), "random_age": ("extended-RN", HOP3)}  # darker fill = more noise
LEARNED = [("QA1", "1-hop"), ("QA1", "3-hop"), ("QA2", "2-hop"), ("QA2", "3-hop"), ("QA3", "3-hop")]
PLAIN = {"fc": "white", "ec": "none", "pad": 0.5}


def three_trainings():
    old = pd.read_csv(LAB09 / "results_test.csv").query("model == '3-hop'")
    return pd.concat([old, pd.read_csv(FOLLOW / "results_original_rn.csv")])


def three_keys(**look):
    return [Line2D([], [], color=HOP3, marker="^", ms=4.6, mfc=fill, mec=HOP3, mew=0.8, label=name, **look) for name, fill in THREE.values()]


def model_label(ax, y, task, model, x=-0.03):
    look = ps.MODELS[model]
    ax.text(x - 0.035, y, f"{task}  {model}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
    ax.plot(x, y, transform=ax.get_yaxis_transform(), marker=look["marker"], ms=4.4, color=look["color"], clip_on=False)


def fig13_original_rn():
    data = three_trainings()
    fig = ps.new_figure(ps.DOUBLE, 109)
    axes = fig.subplots(2, 3, gridspec_kw={"left": 0.105, "right": 0.99, "bottom": 0.09, "top": 0.89, "wspace": 0.08, "hspace": 0.62, "height_ratios": [1.05, 1]})
    for col, task in enumerate(TASKS):
        ax = axes[0, col]
        wide = {t: data[(data.task == task) & (data.training == t)].pivot(index=["condition", "level"], columns="seed", values="accuracy") for t in THREE}
        for training, (_, fill) in THREE.items():
            runs = wide[training].loc["distractors"].T
            range_bars(ax, runs.columns, runs, HOP3)
            ax.plot(runs.columns, runs.mean(), color=HOP3, lw=1.1, marker="^", ms=4.8, mfc=fill, mec=HOP3, mew=0.8, zorder=4)
        ax.set(xlim=(-0.9, 20.9), ylim=(0, 1.04), xticks=[0, 5, 10, 20], yticks=np.arange(0, 1.1, 0.25), xlabel="Distractor budget $N$")
        ax.grid(axis="y")
        ax.tick_params(labelleft=col == 0)
        ps.panel_label(ax, "abc"[col], task)
        ax = axes[1, col]
        for y, training in enumerate(THREE):
            w = wide[training].loc
            age = 100 * (w["distractors", 0] - w["age_shift", 20])
            content = 100 * (w["age_shift", 20] - w["distractors", 20])
            for v, dy, color, hatch in ((age, -0.2, ps.AGE, None), (content, 0.2, ps.CONTENT, "//////")):
                ax.barh(y + dy, v.mean(), height=0.34, fc="white" if hatch else color, ec=color, hatch=hatch, lw=0.7, zorder=2)
                ax.plot(v.to_numpy(), y + dy + np.linspace(-0.1, 0.1, 5), ls="", marker="o", ms=2.7, mfc="white", mec=ps.INK, mew=0.6, zorder=4)
                ax.text(max(v.max(), 0) + 1, y + dy, f"{v.mean():.1f}", va="center", fontsize=7.5, zorder=3, bbox=PLAIN)
        ax.axvline(0, color=ps.INK, lw=0.7, zorder=3)
        ax.axvline(5, color=ps.INK, lw=0.9, dashes=(1.6, 1.0), zorder=1)
        ax.set(xlim=(-2, 38), ylim=(2.5, -0.5), yticks=range(3), xticks=[0, 5, 10, 20, 30], xlabel="Loss of accuracy at $N=20$ (pp)")
        ax.set_yticklabels([name for name, _ in THREE.values()] if col == 0 else [], fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ps.panel_label(ax, "def"[col], task)
    axes[0, 0].set_ylabel("Test accuracy, 3-hop")
    fig.legend(handles=three_keys(lw=1.1), loc="upper center", bbox_to_anchor=(0.55, 1.01), ncol=3, columnspacing=2, handlelength=2.2)
    keys = [Patch(fc=ps.AGE, ec=ps.AGE, label="age contrast"), Patch(fc="white", ec=ps.CONTENT, hatch="//////", label="content contrast"),
            Line2D([], [], ls="", marker="o", ms=2.7, mfc="white", mec=ps.INK, mew=0.6, label="one seed"), Line2D([], [], color=ps.INK, lw=0.9, dashes=(1.6, 1.0), label="5 pp")]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(0.55, 0.462), ncol=4, columnspacing=2, handlelength=1.8)
    ps.save(fig, "fig13_original_rn", MAIN)
    return fig


def fig14_draws():
    table, each = pd.read_csv(FOLLOW / "draws.csv").set_index("quantity"), pd.read_csv(FOLLOW / "draws_each.csv")
    fig = ps.new_figure(ps.DOUBLE, 98)
    left, right = fig.subplots(1, 2, gridspec_kw={"left": 0.055, "right": 0.99, "bottom": 0.1, "top": 0.86, "wspace": 0.36, "width_ratios": [1.2, 1]})
    names = [n for n in NAMES if not n.startswith("H1")]
    for y, name in enumerate(names):
        r = table.loc[name]
        left.plot([100 * r["minimum"]] * 2, [y - 0.38, y + 0.38], color=ps.INK, lw=1.1, dashes=(1.6, 1.0), zorder=1)
        left.plot(100 * each[each.quantity == name]["mean"].to_numpy(), [y + 0.25] * 20, ls="", marker="|", ms=4.5, color=ps.INK_2, mew=0.6, zorder=3)
        left.plot([100 * r.seed_low, 100 * r.seed_high], [y, y], color=ps.INK, lw=1.1, marker="|", ms=5, mew=1.0, zorder=2)
        left.plot(100 * r["mean"], y, marker="D", ms=4, color=ps.INK, zorder=4)
        left.plot(100 * r.lab09_mean, y - 0.25, marker="o", ms=3.4, mfc="white", mec=ps.INK, mew=0.8, ls="", zorder=4)
        left.text(41.5, y, f"{r.draws_with_lab09_label:.0f}/20", va="center", ha="center", fontsize=7.5, weight="bold" if name == "P" else "normal")
    left.text(41.5, -0.82, "draws with\nsame label", fontsize=7.5, va="center", ha="center", linespacing=0.95)
    left.axvline(0, color=ps.INK, lw=0.7)
    left.set(xlim=(-3, 46), ylim=(7.6, -1.15), yticks=range(8), xticks=range(0, 36, 10), xlabel="Difference (pp)")
    left.set_yticklabels(names, fontsize=8, weight="bold")
    for y, (task, model) in enumerate(LEARNED):
        model_label(right, y, task, model)
        for n, dy in ((5, -0.27), (10, 0), (20, 0.27)):
            r = table.loc[f"age-content {task} {model} N={n}"]
            right.plot([100 * r.draw_mean_min, 100 * r.draw_mean_max], [y + dy] * 2, color="#c4c4c4", lw=5, solid_capstyle="butt", zorder=1)
            right.plot([100 * r.seed_low, 100 * r.seed_high], [y + dy] * 2, color=ps.INK, lw=1.1, zorder=2)
            right.plot(100 * r["mean"], y + dy, marker="D", ms=3.4, color=ps.INK, zorder=3)
            right.text(100 * max(r.draw_mean_max, r.seed_high) + 0.8, y + dy, f"$N={n}$", fontsize=7.5, va="center")
    right.axvline(0, color=ps.INK, lw=0.7)
    right.set(xlim=(-1, 36), ylim=(4.55, -0.65), yticks=[], xlabel="Age contrast − content contrast (pp), no-RN")
    for ax, letter, title in ((left, "a", "Quantities of the hypotheses"), (right, "b", "Ages against content")):
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ps.panel_label(ax, letter, title, y=1.0)
    keys = [Line2D([], [], marker="D", ms=4, color=ps.INK, lw=1.1, label="mean of 20 draws, 95% over seeds"), Line2D([], [], ls="", marker="|", ms=5, color=ps.INK_2, label="one new draw"),
            Patch(fc="#c4c4c4", label="range of draws"), Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=ps.INK, mew=0.8, label="original draw"),
            Line2D([], [], color=ps.INK, lw=1.1, dashes=(1.6, 1.0), label="minimum")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.52, 1.01), ncol=5, columnspacing=1.3, handlelength=1.6, handletextpad=0.5)
    ps.save(fig, "fig14_draws", MAIN)
    return fig


def fig15_questions():
    each = pd.read_csv(FOLLOW / "questions_each_seed.csv")
    order = [("BoW", "standard"), ("1-hop", "standard"), ("1-hop", "random_age"), ("2-hop", "standard"), ("2-hop", "random_age"),
             ("3-hop", "standard"), ("3-hop", "original_rn"), ("3-hop", "random_age")]
    fig = ps.new_figure(ps.DOUBLE, 74)
    axes = fig.subplots(1, 3, sharey=True, gridspec_kw={"left": 0.17, "right": 0.99, "bottom": 0.135, "top": 0.85, "wspace": 0.08})
    for ax, task, letter in zip(axes, TASKS, "abc"):
        for y, (model, training) in enumerate(order):
            if ax is axes[0]:
                look = ps.MODELS[model]
                ax.text(-0.1, y, model if model == "BoW" else f"{model}, {THREE[training][0]}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
                ax.plot(-0.055, y, transform=ax.get_yaxis_transform(), marker=look["marker"], ms=4.4, color=look["color"], clip_on=False)
            runs = each[(each.task == task) & (each.model == model) & (each.training == training)]
            if runs.empty:
                ax.text(50, y, "not trained", ha="center", va="center", fontsize=7.5, color=ps.INK_2, style="italic", bbox=PLAIN)
                continue
            for column, dy, face in (("follows_new", -0.15, ps.INK), ("keeps_old", 0.18, "white")):
                v = 100 * runs[column]
                ax.plot([v.min(), v.max()], [y + dy] * 2, color=ps.INK_2, lw=1.1, zorder=2)
                ax.plot(v.mean(), y + dy, marker="D", ms=3.8, mfc=face, mec=ps.INK, mew=0.8, zorder=3)
            ax.plot(100 * runs.new_answer_by_coincidence.mean(), y - 0.15, marker="|", ms=8, color=ps.INK_2, mew=1.2, zorder=4)
        ax.axvline(50, color=ps.INK, lw=0.9, dashes=(1.6, 1.0), zorder=1)
        ax.set(xlim=(-3, 103), ylim=(7.6, -0.6), yticks=[], xticks=[0, 25, 50, 75, 100], xlabel="Share of the main group (%)")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ps.panel_label(ax, letter, task, y=1.0)
    keys = [Line2D([], [], color=ps.INK_2, marker="D", ms=3.8, mfc=ps.INK, mec=ps.INK, lw=1.1, label="gives the new answer"), Line2D([], [], color=ps.INK_2, marker="D", ms=3.8, mfc="white", mec=ps.INK, lw=1.1, label="keeps the old answer"),
            Line2D([], [], ls="", marker="|", ms=8, mew=1.2, color=ps.INK_2, label="new answer by coincidence"), Line2D([], [], color=ps.INK, lw=0.9, dashes=(1.6, 1.0), label="50%")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.56, 1.02), ncol=4, columnspacing=1.6, handlelength=1.8)
    ps.save(fig, "fig15_questions", MAIN)
    return fig


def figA9_anchor_followup():
    table = pd.read_csv(FOLLOW / "unplanned_by_anchor_age.csv").query("model == '3-hop'")
    fig = ps.new_figure(ps.DOUBLE, 62)
    axes = fig.subplots(1, 4, sharey=True, gridspec_kw={"left": 0.08, "right": 0.99, "bottom": 0.17, "top": 0.83, "wspace": 0.1})
    panels = [("age-only control, N=20", t, f"{t}, age-only") for t in TASKS] + [("random question, main group", "QA2", "QA2, new question")]
    for ax, (analysis, task, title), letter in zip(axes, panels, "abcd"):
        for i, (training, (_, fill)) in enumerate(THREE.items()):
            part = table[(table.analysis == analysis) & (table.task == task) & (table.training == training)]
            wide = part.pivot(index="seed", columns="anchor_age", values="accuracy")[["0-4", "5-7", "8+"]]
            x = np.arange(3) + (i - 1) * 0.2
            range_bars(ax, x, wide, HOP3)
            ax.plot(x, wide.mean(), color=HOP3, lw=0.8, marker="^", ms=4.8, mfc=fill, mec=HOP3, mew=0.8, zorder=4)
        ax.set(xlim=(-0.5, 2.5), ylim=(0, 1.04), xticks=range(3), yticks=np.arange(0, 1.1, 0.25), xlabel=r"Age of the anchor, $\tau$")
        ax.set_xticklabels(["0–4", "5–7", "8+"])
        ax.grid(axis="y")
        ps.panel_label(ax, letter, title)
    axes[0].set_ylabel("Test accuracy, 3-hop")
    fig.legend(handles=three_keys(lw=0.8) + [Line2D([], [], color=HOP3, ls="", marker="|", ms=7, mew=0.7, label="range of seeds")],
               loc="upper center", bbox_to_anchor=(0.54, 1.02), ncol=4, columnspacing=2, handlelength=2.2)
    ps.save(fig, "figA9_anchor_followup", APPENDIX)
    return fig


# ================================================================ appendix
def figA1_training():
    data = pd.read_csv(LAB09 / "training_history.csv")
    fig = ps.new_figure(ps.DOUBLE, 88)
    grid = fig.add_gridspec(2, 3, left=0.105, right=0.995, bottom=0.105, top=0.88, wspace=0.1, hspace=0.24)
    for row, training in enumerate(ps.TRAININGS):
        for col, task in enumerate(TASKS):
            ax = fig.add_subplot(grid[row, col])
            for model, look in ps.MODELS.items():
                runs = data[(data.task == task) & (data.training == training) & (data.model == model)]
                for _, run in runs.groupby("seed"):
                    ax.plot(run.epoch, run.val_acc, color=look["color"], lw=0.6, zorder=2)
                    best = run[run.selected]
                    ax.plot(best.epoch, best.val_acc, ls="", marker=look["marker"], ms=3.2, mfc=look["color"], mec="white", mew=0.3, zorder=3)
            ax.set(xlim=(0, 61.5), ylim=(0, 1.04), xticks=[0, 20, 40, 60], yticks=np.arange(0, 1.1, 0.25))
            ax.grid(axis="y")
            ax.tick_params(labelleft=col == 0, labelbottom=row == 1)
            ps.panel_label(ax, "abcdef"[3 * row + col], task)
            if col == 0:
                ax.set_ylabel("Validation accuracy")
                row_name(ax, training, -0.335)
            if row == 1:
                ax.set_xlabel("Epoch")
    keys = [Line2D([], [], color=v["color"], lw=0.8, marker=v["marker"], ms=3.6, mew=0.3, label=v["label"]) for v in ps.MODELS.values()]
    keys.append(Line2D([], [], ls="", marker="o", ms=3.4, color=ps.INK, label="selected epoch"))
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.095, 1.01), ncol=5, columnspacing=1.5, handlelength=2)
    ps.save(fig, "figA1_training", APPENDIX)
    return fig


def figA2_word_order():
    fig = ps.new_figure(ps.SINGLE, 58)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 77), ylim=(0, 58))
    ax.axis("off")
    first, second = "Mary went to the kitchen.", "Mary went to the garden."
    for x, story, answer, name in ((0.5, (first, second), "garden", "Story 1"), (40.5, (second, first), "kitchen", "Story 2")):
        ax.text(x + 18, 55, name, ha="center", va="center", fontsize=8, weight="bold")
        for i, sentence in enumerate(story):
            mp.box(ax, x, 45 - 7 * i, 36, 5.6, sentence, size=7.5)
        ax.text(x + 18, 33, f"answer: {answer}", ha="center", va="center", fontsize=8)
        mp.arrow(ax, (x + 18, 30.4), (38.5 + (-9 if x < 10 else 9), 24.4))
    mp.box(ax, 8, 13.4, 61, 11, face="#eeeeee")
    ax.text(38.5, 21.4, "the same bag of words", ha="center", va="center", fontsize=7.5, color=ps.INK_2)
    ax.text(38.5, 16.6, "mary 2,  went 2,  to 2,  the 2,  kitchen 1,  garden 1", ha="center", va="center", fontsize=7.5)
    mp.arrow(ax, (38.5, 13.4), (38.5, 8.4))
    ax.text(38.5, 5, "Where is Mary?  The same prediction for both stories.", ha="center", va="center", fontsize=8)
    ps.save(fig, "figA2_word_order", APPENDIX)
    return fig


def figA3_data():
    data = pd.read_csv(DATA / "story_statistics.csv")
    looks = {"QA1": {"dashes": (1.2, 1.2), "marker": "o"}, "QA2": {"dashes": (4, 1.4), "marker": "s"}, "QA3": {"dashes": (), "marker": "^"}}
    fig = ps.new_figure(ps.DOUBLE, 60)
    a, b, c = fig.subplots(1, 3, gridspec_kw={"left": 0.075, "right": 0.985, "bottom": 0.165, "top": 0.8, "wspace": 0.3})
    for task, look in looks.items():
        part = data[data.task == task]
        lengths = part[part.measure == "sentences, training"]
        a.step(np.r_[0, lengths.value], np.r_[0, lengths["count"].cumsum() / lengths["count"].sum()], where="post", color=ps.INK, lw=1.1, dashes=look["dashes"])
        depth = [np.average(g.value, weights=g["count"]) for g in (part[part.measure == f"depth, N={n}"] for n in mp.LEVELS)]
        b.plot(mp.LEVELS, depth, color=ps.INK, lw=1.1, marker=look["marker"], ms=3.8, dashes=look["dashes"])
        b.text(20.7, depth[-1] + (0.5 if task == "QA3" else -0.4 if task == "QA2" else 0), task, fontsize=8, va="center")
        place = part[part.measure == "distractor position, N=20"]
        c.plot(place.value, place["count"] / place["count"].sum(), color=ps.INK, lw=1.1, marker=look["marker"], ms=3.8, dashes=look["dashes"])
    a.axvline(50, color=ps.RULE, lw=0.8)
    a.text(62, 0.12, "memory limit:\n50 sentences", fontsize=7.5, va="center", color=ps.INK_2)
    a.set(xlim=(0, 325), xticks=[0, 50, 100, 200, 300], ylim=(0, 1.03), yticks=np.arange(0, 1.1, 0.25), xlabel="Sentences before the question", ylabel="Share of questions")
    b.set(xlim=(-0.8, 25), ylim=(0, 16), yticks=[0, 5, 10, 15], xticks=mp.LEVELS, xlabel="Distractor budget, $N$", ylabel="Depth of the oldest fact")
    c.axhline(0.1, color=ps.RULE, lw=0.8, zorder=0)
    c.text(0.98, 0.092, "uniform", fontsize=7.5, color=ps.INK_2, ha="right", va="top")
    c.set(xlim=(0, 1), ylim=(0, 0.2), yticks=[0, 0.05, 0.1, 0.15, 0.2], xlabel="Position (0 = oldest, 1 = last)", ylabel="Share of distractors")
    for ax, letter, title in ((a, "a", "Story length"), (b, "b", "Supporting facts"), (c, "c", "Distractors, $N=20$")):
        ax.grid(axis="y")
        ps.panel_label(ax, letter, title)
    keys = [Line2D([], [], color=ps.INK, lw=1.1, dashes=v["dashes"], marker=v["marker"], ms=3.8, label=k) for k, v in looks.items()]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.065, 1.015), ncol=3, columnspacing=1.8, handlelength=2.6)
    ps.save(fig, "figA3_data", APPENDIX)
    return fig


def figA4_recency_all():
    data = pd.read_csv(LAB10 / "recency_curves.csv")
    fig = ps.new_figure(ps.DOUBLE, 108)
    axes = fig.subplots(3, 3, sharex=True, gridspec_kw={"left": 0.085, "right": 0.985, "bottom": 0.085, "top": 0.9, "wspace": 0.16, "hspace": 0.26})
    for hop in range(3):
        for col, task in enumerate(TASKS):
            ax = axes[hop, col]
            recency(ax, data, task, hop + 1)
            ps.panel_label(ax, "abcdefghi"[3 * hop + col], f"{task}, hop {hop + 1}")
            if hop == 2:
                ax.set_xlabel(r"Age, $\tau$")
        axes[hop, 0].set_ylabel(rf"$\overline{{\mathbf{{u}}^{hop + 1}\!\cdot\mathbf{{T}}_A(\tau)}}$")
    fig.align_ylabels(axes[:, 0])
    fig.legend(handles=RECENCY_KEYS, loc="upper left", bbox_to_anchor=(0.075, 1.008), ncol=4, columnspacing=1.5, handlelength=2.2)
    ps.save(fig, "figA4_recency_all", APPENDIX)
    return fig


def figA5_gap_validation():
    return gap_figure(pd.read_csv(LAB10 / "interventions.csv"), "figA5_gap_validation", APPENDIX, "Validation accuracy, 3-hop")


def figA6_attention_success():
    def found(ax):
        table = pd.read_csv(LAB10 / "retrieval_qa2.csv").query("training == 'standard' and condition == 'age shift'")
        for x, column in enumerate(("accuracy if found", "accuracy if not found")):
            ax.plot(x + np.linspace(-0.14, 0.14, 5), table[column], ls="", marker="^", ms=4, mfc="white", mec=HOP3, mew=0.8, zorder=3)
            ax.plot([x - 0.25, x + 0.25], [table[column].mean()] * 2, color=HOP3, lw=1.3, zorder=2)
            ax.text(x, table[column].mean() + (-0.09 if x == 0 else 0.1), f"{table[column].mean():.2f}", ha="center", va="center", fontsize=7.5)
        ax.set(xlim=(-0.5, 1.5), ylim=(0, 1.02), xticks=[0, 1], yticks=np.arange(0, 1.1, 0.25))
        ax.set_xticklabels(["found", "missed"], fontsize=8)
        ax.grid(axis="y")
        ax.set_ylabel("Accuracy, age-only", labelpad=2)
        ps.panel_label(ax, "c", "Anchor in hop 1", x=-0.36, y=1.115)
    return mp.attention("success", found, "figA6_attention_success", APPENDIX)[0]


def figA7_development():
    data = pd.read_csv(mp.ROOT / "experiments/diagnostics/results/convergence.csv")
    data = data[(data.model == "3-hop") & (data.training == "standard")]
    rows = [("no $\\mathbf{H}$, Adam 0.005", 0, "adam", 0.005, 0), ("no $\\mathbf{H}$, SGD recipe", 0, "sgd", 0.01, 1), ("$\\mathbf{H}$, Adam 0.003", 1, "adam", 0.003, 0),
            ("$\\mathbf{H}$, Adam 0.005", 1, "adam", 0.005, 0), ("$\\mathbf{H}$, Adam 0.005, clipping", 1, "adam", 0.005, 1), ("$\\mathbf{H}$, Adam 0.01", 1, "adam", 0.01, 0),
            ("$\\mathbf{H}$, SGD recipe (chosen)", 1, "sgd", 0.01, 1)]
    fig = ps.new_figure(ps.DOUBLE, 62)
    axes = fig.subplots(1, 2, sharex=True, gridspec_kw={"left": 0.235, "right": 0.985, "bottom": 0.165, "top": 0.9, "wspace": 0.13})
    drawn = 0
    for ax, task, letter in zip(axes, ("QA2", "QA3"), "ab"):
        for i, (name, h, optimizer, lr, clip) in enumerate(rows):
            runs = data[(data.task == task) & (data.hop_matrix == h) & (data.optimizer == optimizer) & np.isclose(data.lr, lr) & ((data["clip"] > 0) == bool(clip))]
            drawn += len(runs)
            ax.plot(runs.val_accuracy, -i + np.linspace(-0.24, 0.24, len(runs)) if len(runs) else [], ls="", marker="^", ms=3.6, mfc="white" if not h else HOP3, mec=HOP3, mew=0.7, zorder=3)
            if runs.empty:
                ax.text(0.02, -i, "not run", fontsize=7.5, color=ps.INK_2, va="center", style="italic")
            if task == "QA2":
                ax.text(-0.03, -i, name, ha="right", va="center", fontsize=8, transform=ax.get_yaxis_transform(), weight="bold" if "chosen" in name else "normal")
        ax.set(xlim=(0, 1.03), ylim=(-6.6, 0.6), yticks=[-i for i in range(7)], xticks=np.arange(0, 1.1, 0.25), xlabel="Clean validation accuracy, 3-hop")
        ax.tick_params(axis="y", length=0, labelleft=False)
        ax.grid(axis="both")
        ps.panel_label(ax, letter, task, y=1.01)
    assert drawn == len(data[data.task != "QA1"]), (drawn, len(data[data.task != "QA1"]))
    ps.save(fig, "figA7_development", APPENDIX)
    return fig


def figA8_errors():
    errors = pd.read_csv(LAB10 / "errors.csv").query("training == 'standard'").groupby(["task", "error"])["count"].sum().unstack(fill_value=0)
    groups = pd.read_csv(LAB10 / "known_or_new_anchor_age.csv")
    kinds = {"another place of the same person": ("#3a3a3a", None, "another place of the same person"),
             "place of another person": ("#bdbdbd", None, "place of another person"), "no place of the story": ("white", "/////", "not in the story")}
    fig = ps.new_figure(ps.DOUBLE, 62)
    a, b = fig.subplots(1, 2, gridspec_kw={"left": 0.075, "right": 0.992, "bottom": 0.165, "top": 0.77, "wspace": 0.25})
    for i, task in enumerate(TASKS):
        left, total = 0, errors.loc[task].sum()
        for kind, (face, hatch, _) in kinds.items():
            share = errors.loc[task, kind] / total
            a.barh(-i, share, left=left, height=0.55, fc=face, ec=ps.INK_2, hatch=hatch, lw=0.6)
            if share > 0.05:
                a.text(left + share / 2, -i, f"{100 * share:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if face == "#3a3a3a" else ps.INK)
            left += share
        a.text(0.012, -i + 0.39, f"{total:,} errors", fontsize=7.5, color=ps.INK_2, va="center")
    a.set(xlim=(0, 1), ylim=(-2.4, 0.62), yticks=[0, -1, -2], xticks=np.arange(0, 1.1, 0.25), xlabel="Share of the wrong answers")
    a.set_yticklabels(TASKS, fontsize=8)
    a.tick_params(axis="y", length=0)
    for i, task in enumerate(TASKS):
        for training, dx in (("standard", -0.2), ("random_age", 0.2)):
            part = groups[(groups.task == task) & (groups.training == training)].set_index("seed")
            for column, shift, face in (("accuracy, known age", -0.08, ps.AGE), ("accuracy, new age", 0.08, "white")):
                b.plot(i + dx + shift + np.zeros(5), part[column], ls="", marker="D" if training == "standard" else "o", ms=3.6, mfc=face, mec=ps.AGE, mew=0.7, zorder=3)
    b.set(xlim=(-0.5, 2.5), ylim=(0, 1.04), xticks=range(3), yticks=np.arange(0, 1.1, 0.25), ylabel="Validation accuracy, 3-hop")
    b.set_xticklabels(TASKS, fontsize=8)
    b.tick_params(axis="x", length=0)
    b.grid(axis="y")
    ps.panel_label(a, "a", "Wrong answers, no-RN", y=1.02)
    ps.panel_label(b, "b", "Age of the anchor", y=1.02)
    fig.legend(handles=[Patch(fc=f, ec=ps.INK_2, hatch=h, lw=0.6, label=t) for f, h, t in kinds.values()], loc="upper left", bbox_to_anchor=(0.065, 1.015),
               ncol=2, columnspacing=1.0, handlelength=1.4, fontsize=7.5)
    keys = [Line2D([], [], ls="", marker="D", ms=3.6, mfc=ps.AGE, mec=ps.AGE, label="no-RN, age 0–4"), Line2D([], [], ls="", marker="D", ms=3.6, mfc="white", mec=ps.AGE, mew=0.7, label="no-RN, older"),
            Line2D([], [], ls="", marker="o", ms=3.6, mfc=ps.AGE, mec=ps.AGE, label="extended-RN, age 0–4"), Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=ps.AGE, mew=0.7, label="extended-RN, older")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.565, 1.015), ncol=2, columnspacing=1.0, handlelength=1.0, fontsize=7.5)
    ps.save(fig, "figA8_errors", APPENDIX)
    return fig


FIGURES = {name.split("_")[0]: f for name, f in list(globals().items()) if name.startswith("fig") and callable(f)}

if __name__ == "__main__":
    ps.set_style()
    for key in sys.argv[1:] or FIGURES:
        FIGURES[key]()
        ps.plt.close("all")
        print(key)
