"""Figures and tables of the follow-up experiments, in the look of the paper. Reads the CSV files of this folder only.

python experiments/lab12_followup/make_figures.py
These figures are NOT in the paper. They stay here until the results are reviewed.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reports/paper/figures"))
import paperstyle as ps  # noqa: E402

FIGURES, TABLES = HERE / "figures", HERE / "tables"
TASKS, SEEDS = ["QA1", "QA2", "QA3"], [42, 43, 44, 45, 46]
HOP3 = ps.MODELS["3-hop"]["color"]
LOOK = {"standard": ("no-RN", "white", (3.2, 1.6)), "original_rn": ("original RN", ps.HOP3_LIGHT, (1.2, 1.2)), "random_age": ("extended-RN", HOP3, ())}
WHITE = {"fc": "white", "ec": "none", "pad": 0.6}
minus = lambda text: text.replace("-", "−")


def values(text):
    return 100 * np.array([float(v) for v in text.split()])


def three_hop():
    old = pd.read_csv(ROOT / "experiments/lab09/results_test.csv").query("model == '3-hop'")
    return pd.concat([old, pd.read_csv(HERE / "results_original_rn.csv")])


def contrasts():
    wide = 100 * three_hop().pivot_table(index=["task", "training", "seed", "level"], columns="condition", values="accuracy")
    rows = []
    for (task, training, seed), g in wide.groupby(level=[0, 1, 2]):
        g = g.droplevel([0, 1, 2])
        for n in (5, 10, 20):
            clean, aged, full = g.distractors[0], g.age_shift[n], g.distractors[n]
            rows.append({"task": task, "training": training, "seed": seed, "level": n, "age": clean - aged, "content": aged - full, "total": clean - full})
    return pd.DataFrame(rows)


def fig_draws():
    table, each = pd.read_csv(HERE / "draws.csv").set_index("quantity"), pd.read_csv(HERE / "draws_each.csv")
    fig = ps.new_figure(ps.DOUBLE, 98)
    left, right = fig.subplots(1, 2, gridspec_kw={"left": 0.1, "right": 0.99, "bottom": 0.1, "top": 0.87, "wspace": 0.36, "width_ratios": [1.15, 1]})
    names = ["P", "H2a", "H2b", "H3", "H4a", "H4b", "H4c", "H5"]
    for y, name in enumerate(names):
        r = table.loc[name]
        left.plot([100 * r["minimum"]] * 2, [y - 0.4, y + 0.4], color=ps.INK_2, lw=0.9, dashes=(2, 1.2), zorder=1)
        draws = 100 * each[each.quantity == name]["mean"].to_numpy()
        left.plot(draws, [y + 0.24] * 20, ls="", marker="|", ms=4.5, color=ps.INK_2, mew=0.6, zorder=3)
        left.plot([100 * r.seed_low, 100 * r.seed_high], [y, y], color=HOP3, lw=1.2, zorder=2)
        left.plot(100 * r["mean"], y, marker="D", ms=4, color=HOP3, zorder=4)
        left.plot(100 * r.lab09_mean, y - 0.24, marker="o", ms=3.6, mfc="white", mec=ps.INK, mew=0.8, ls="", zorder=4)
        left.text(37, y, f"{r.draws_with_lab09_label:.0f}/20", va="center", ha="left", fontsize=7.5)
    left.text(37, -0.75, "same\nlabel", fontsize=7.5, va="center", ha="left", linespacing=0.95)
    left.axvline(0, color=ps.INK, lw=0.7)
    left.set(xlim=(-3, 43), ylim=(7.6, -1.1), yticks=range(8), xticks=range(0, 36, 10), xlabel="Effect (pp)")
    left.set_yticklabels(names, fontsize=8)
    configurations = [("QA1", "1-hop"), ("QA1", "3-hop"), ("QA2", "2-hop"), ("QA2", "3-hop"), ("QA3", "3-hop")]
    for y, (task, model) in enumerate(configurations):
        for n, dy in ((5, -0.27), (10, 0), (20, 0.27)):
            r = table.loc[f"age-content {task} {model} N={n}"]
            right.plot([100 * r.draw_mean_min, 100 * r.draw_mean_max], [y + dy] * 2, color="#c4c4c4", lw=4.5, solid_capstyle="butt", zorder=1)
            right.plot([100 * r.seed_low, 100 * r.seed_high], [y + dy] * 2, color=ps.AGE, lw=1.1, zorder=2)
            right.plot(100 * r["mean"], y + dy, marker="D", ms=3.6, color=ps.AGE, zorder=3)
            right.text(100 * max(r.draw_mean_max, r.seed_high) + 0.7, y + dy, f"$N={n}$", fontsize=7.5, va="center")
    right.axvline(0, color=ps.INK, lw=0.7)
    right.set(xlim=(-1, 36), ylim=(4.55, -0.65), yticks=range(5), xlabel="Age contrast − content contrast (pp), no-RN")
    right.set_yticklabels([f"{t}  {m}" for t, m in configurations], fontsize=8)
    for ax, letter, title in ((left, "a", "Quantities of the original study"), (right, "b", "Exploratory central observation")):
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ps.panel_label(ax, letter, title, y=1.0)
    keys = [Line2D([], [], marker="D", ms=4, color=HOP3, lw=1.2, label="mean of 20 draws, 95% seed interval"),
            Line2D([], [], ls="", marker="|", ms=5, color=ps.INK_2, label="one new draw"),
            Patch(fc="#c4c4c4", label="range of draws"),
            Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=ps.INK, label="Lab 09 draw"),
            Line2D([], [], color=ps.INK_2, lw=0.9, dashes=(2, 1.2), label="minimum")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.53, 1.01), ncol=5, columnspacing=1.2, handlelength=1.6, handletextpad=0.5)
    ps.save(fig, "followup1_draws", FIGURES)


def fig_original_rn():
    data, table = three_hop(), contrasts()
    fig = ps.new_figure(ps.DOUBLE, 108)
    axes = fig.subplots(2, 3, gridspec_kw={"left": 0.105, "right": 0.99, "bottom": 0.09, "top": 0.89, "wspace": 0.08, "hspace": 0.52, "height_ratios": [1, 1.12]})
    for col, task in enumerate(TASKS):
        ax = axes[0, col]
        for training, (label, fill, dashes) in LOOK.items():
            runs = data[(data.task == task) & (data.training == training) & (data.condition == "distractors")].pivot(index="seed", columns="level", values="accuracy")
            for line in runs.to_numpy():
                ax.plot(runs.columns, line, color=HOP3, lw=0.4, alpha=0.35, dashes=dashes or (None, None))
            ax.plot(runs.columns, runs.mean(), color=HOP3, lw=1.3, dashes=dashes or (None, None), marker="^", ms=4.8, mfc=fill, mec=HOP3, mew=0.8, zorder=4)
        ax.set(xlim=(-0.8, 20.8), ylim=(0.6, 1.015), xticks=[0, 5, 10, 20], yticks=[0.6, 0.7, 0.8, 0.9, 1.0], xlabel="Added distractors, $N$")
        ax.grid(axis="y")
        ps.panel_label(ax, "abc"[col], task)
        ax = axes[1, col]
        for y, training in enumerate(LOOK):
            runs = table[(table.task == task) & (table.training == training) & (table.level == 20)]
            for part, dy, color, hatch in (("age", -0.2, ps.AGE, None), ("content", 0.2, ps.CONTENT, "//////")):
                v = runs[part].to_numpy()
                ax.barh(y + dy, v.mean(), height=0.34, fc="white" if hatch else color, ec=color, hatch=hatch, lw=0.7, zorder=2)
                ax.plot(v, y + dy + np.linspace(-0.1, 0.1, 5), ls="", marker="o", ms=2.7, mfc="white", mec=ps.INK, mew=0.6, zorder=4)
                ax.text(max(v.max(), 0) + 1, y + dy, minus(f"{v.mean():.1f}"), va="center", fontsize=7.5, zorder=3, bbox=WHITE)
        ax.axvline(0, color=ps.INK, lw=0.7, zorder=3)
        ax.axvline(5, color=ps.INK_2, lw=0.8, dashes=(2, 1.2), zorder=1)
        ax.set(xlim=(-2, 38), ylim=(2.5, -0.5), yticks=range(3), xticks=[0, 5, 10, 20, 30], xlabel="Loss of accuracy at $N=20$ (pp)")
        ax.set_yticklabels([LOOK[t][0] for t in LOOK] if col == 0 else [], fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ps.panel_label(ax, "def"[col], task)
        axes[0, col].tick_params(labelleft=col == 0)
    axes[0, 0].set_ylabel("Test accuracy, 3-hop")
    top = [Line2D([], [], color=HOP3, lw=1.3, dashes=d or (None, None), marker="^", ms=4.8, mfc=f, mec=HOP3, mew=0.8, label=n) for n, f, d in LOOK.values()]
    fig.legend(handles=top, loc="upper center", bbox_to_anchor=(0.55, 1.01), ncol=3, columnspacing=2, handlelength=2.6)
    low = [Patch(fc=ps.AGE, ec=ps.AGE, label="age contrast"), Patch(fc="white", ec=ps.CONTENT, hatch="//////", label="content contrast"),
           Line2D([], [], ls="", marker="o", ms=2.7, mfc="white", mec=ps.INK, mew=0.6, label="one seed"),
           Line2D([], [], color=ps.INK_2, lw=0.8, dashes=(2, 1.2), label="5 pp")]
    fig.legend(handles=low, loc="center", bbox_to_anchor=(0.55, 0.482), ncol=4, columnspacing=2, handlelength=1.8)
    ps.save(fig, "followup2_original_rn", FIGURES)


def fig_questions():
    each = pd.read_csv(HERE / "questions_each_seed.csv")
    order = [("BoW", "standard"), ("1-hop", "standard"), ("1-hop", "random_age"), ("2-hop", "standard"), ("2-hop", "random_age"),
             ("3-hop", "standard"), ("3-hop", "original_rn"), ("3-hop", "random_age")]
    fig = ps.new_figure(ps.DOUBLE, 72)
    axes = fig.subplots(1, 3, sharey=True, gridspec_kw={"left": 0.155, "right": 0.99, "bottom": 0.14, "top": 0.85, "wspace": 0.08})
    for ax, task, letter in zip(axes, TASKS, "abc"):
        for y, (model, training) in enumerate(order):
            runs = each[(each.task == task) & (each.model == model) & (each.training == training)]
            if runs.empty:
                ax.text(50, y, "not in the design", ha="center", va="center", fontsize=7.5, color=ps.INK_2, style="italic", bbox=WHITE)
                continue
            for column, dy, marker, fill, color in (("follows_new", -0.13, "o", HOP3, HOP3), ("keeps_old", 0.17, "s", "white", ps.CONTENT)):
                v = 100 * runs[column]
                ax.plot([v.min(), v.max()], [y + dy] * 2, color=color, lw=1.6, zorder=2)
                ax.plot(v.mean(), y + dy, marker=marker, ms=4.2, mfc=fill, mec=color, mew=0.9, zorder=3)
            ax.plot(100 * runs.new_answer_by_coincidence.mean(), y - 0.13, marker="|", ms=8, color=ps.INK, mew=1, zorder=4)
        ax.axvline(50, color=ps.INK_2, lw=0.8, dashes=(2, 1.2), zorder=1)
        ax.set(xlim=(-3, 103), ylim=(7.6, -0.6), yticks=range(8), xticks=[0, 25, 50, 75, 100], xlabel="Share of the main group (%)")
        ax.set_yticklabels([m if m == "BoW" else f"{m}  {LOOK[t][0]}" for m, t in order], fontsize=8)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ps.panel_label(ax, letter, task, y=1.0)
    keys = [Line2D([], [], color=HOP3, marker="o", ms=4.2, lw=1.6, label="gives the new answer (range of seeds)"),
            Line2D([], [], color=ps.CONTENT, marker="s", ms=4.2, mfc="white", lw=1.6, label="keeps the old answer"),
            Line2D([], [], ls="", marker="|", ms=8, color=ps.INK, label="new answer by coincidence")]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.56, 1.02), ncol=3, columnspacing=1.6, handlelength=1.8)
    ps.save(fig, "followup3_questions", FIGURES)


def fig_unplanned():
    table = pd.read_csv(HERE / "unplanned_by_anchor_age.csv").query("model == '3-hop'")
    fig = ps.new_figure(ps.DOUBLE, 62)
    axes = fig.subplots(1, 4, sharey=True, gridspec_kw={"left": 0.08, "right": 0.99, "bottom": 0.17, "top": 0.83, "wspace": 0.1})
    panels = [("age-only control, N=20", t, f"{t}, age-only") for t in TASKS] + [("random question, main group", "QA2", "QA2, new question")]
    for ax, (analysis, task, title), letter in zip(axes, panels, "abcd"):
        for i, (training, (label, fill, dashes)) in enumerate(LOOK.items()):
            wide = table[(table.analysis == analysis) & (table.task == task) & (table.training == training)].pivot(index="seed", columns="anchor_age", values="accuracy")[["0-4", "5-7", "8+"]]
            x = np.arange(3) + (i - 1) * 0.17
            ax.plot(x, wide.mean(), color=HOP3, lw=1.1, dashes=dashes or (None, None), marker="^", ms=4.8, mfc=fill, mec=HOP3, mew=0.8, zorder=4)
            ax.vlines(x, wide.min(), wide.max(), color=HOP3, lw=0.8, zorder=2)
        ax.set(xlim=(-0.5, 2.5), ylim=(0, 1.03), xticks=range(3), yticks=np.arange(0, 1.1, 0.25), xlabel="Age of the anchor")
        ax.set_xticklabels(["0–4", "5–7", "8+"])
        ax.grid(axis="y")
        ps.panel_label(ax, letter, title)
    axes[0].set_ylabel("Share of correct answers")
    keys = [Line2D([], [], color=HOP3, lw=1.1, dashes=d or (None, None), marker="^", ms=4.8, mfc=f, mec=HOP3, mew=0.8, label=n) for n, f, d in LOOK.values()]
    fig.legend(handles=keys + [Line2D([], [], color=HOP3, lw=0.8, label="range of seeds")], loc="upper center", bbox_to_anchor=(0.54, 1.02), ncol=4, columnspacing=2, handlelength=2.6)
    ps.save(fig, "followup4_unplanned_anchor_age", FIGURES)


# ---------------------------------------------------------------- tables

def write_table(name, frame):
    """CSV, Markdown and LaTeX (booktabs) versions of the same text table."""
    frame.to_csv(TABLES / f"{name}.csv", index=False)
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in frame.itertuples(index=False)]
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tex = lambda t: str(t).replace("%", r"\%").replace("−", "$-$").replace("–", "--")
    body = [" & ".join(map(tex, frame.columns)) + r" \\", r"\midrule"] + [" & ".join(map(tex, r)) + r" \\" for r in frame.itertuples(index=False)]
    text = "\n".join([rf"\begin{{tabular}}{{{'l' * len(frame.columns)}}}", r"\toprule", *body, r"\bottomrule", r"\end{tabular}"])
    (TABLES / f"{name}.tex").write_text(text + "\n", encoding="utf-8")


def number(x, digits=1):
    return minus(f"{round(x, digits) + 0.0:.{digits}f}")


def interval(r, kind):
    return f"[{number(100 * r[kind + '_low'])}, {number(100 * r[kind + '_high'])}]"


def small_p(p):
    return "–" if pd.isna(p) else "< 0.001" if p < 0.001 else f"{p:.3f}"


def tables():
    TABLES.mkdir(exist_ok=True)
    rows = []
    for r in pd.read_csv(HERE / "draws.csv").to_dict("records"):
        first = not r["quantity"].startswith("age-content")
        rows.append({"Quantity": r["quantity"], "Lab 09": number(100 * r["lab09_mean"]) if first else "–", "Lab 09 verdict": r["lab09_verdict"] if first else "exploratory",
                     "Mean, 20 draws": number(100 * r["mean"]), "Seed interval": interval(r, "seed"), "Story interval": interval(r, "story"), "Crossed interval": interval(r, "crossed"),
                     "Five seeds": minus(" / ".join(f"{v:.1f}" for v in values(r["values"]))), "Range of draws": f"{number(100 * r['draw_mean_min'])} to {number(100 * r['draw_mean_max'])}",
                     "Averaged label": r["averaged_label"] if first else "larger in all seeds", "Draws, same label": f"{r['draws_with_lab09_label']:.0f}/20",
                     "SD seed / draw / rest": " / ".join(f"{100 * r[c]:.1f}" for c in ("sd_seed", "sd_draw", "sd_rest")), "Reading": r["stability"]})
    write_table("draws", pd.DataFrame(rows))
    rows = []
    for r in pd.read_csv(HERE / "original_rn.csv").query("question != 'described'").to_dict("records"):
        rows.append({"Distractors": r["distractors"], "Question": r["question"], "Task": r["task"], "Quantity": r["text"], "Mean": number(100 * r["mean"]), "Seed interval": interval(r, "seed"),
                     "Story interval": interval(r, "story"), "Five seeds": minus(" / ".join(f"{v:.1f}" for v in values(r["values"]))), "p (Holm)": small_p(r["p_holm"]), "Answer": r["answer"]})
    write_table("original_rn", pd.DataFrame(rows))
    data, parts, rows = three_hop(), contrasts(), []
    for task in TASKS:
        for training in LOOK:
            for n in (5, 10, 20):
                acc = lambda level: 100 * data[(data.task == task) & (data.training == training) & (data.condition == "distractors") & (data.level == level)].accuracy
                g = parts[(parts.task == task) & (parts.training == training) & (parts.level == n)]
                rows.append({"Task": task, "Training": LOOK[training][0], "N": n, "Clean": number(acc(0).mean()), "With distractors": number(acc(n).mean()), "Total loss": number(g.total.mean()),
                             "Age contrast": number(g.age.mean()), "Content contrast": number(g.content.mean()),
                             "Age, five seeds": minus(" / ".join(f"{v:.1f}" for v in g.age)), "Content, five seeds": minus(" / ".join(f"{v:.1f}" for v in g.content))})
    write_table("three_trainings", pd.DataFrame(rows))
    each, rows = pd.read_csv(HERE / "questions_each_seed.csv"), []
    reading = pd.read_csv(HERE / "questions.csv").set_index(["task", "model", "training"]).reading
    for key, g in each.groupby(["task", "model", "training"]):
        spread = lambda c: f"{100 * g[c].mean():.1f} ({100 * g[c].min():.1f}–{100 * g[c].max():.1f})"
        rows.append({"Task": key[0], "Model": key[1], "Training": LOOK[key[2]][0] if key[1] != "BoW" else "–", "Accuracy, original question": spread("clean_accuracy_in_group"),
                     "New answer": spread("follows_new"), "New answer by coincidence": f"{100 * g.new_answer_by_coincidence.mean():.1f}", "Old answer": spread("keeps_old"),
                     "Other": f"{100 * g.other.mean():.1f}", "Same prediction": f"{100 * g.answer_unchanged.mean():.1f}", "Reading": reading[key]})
    write_table("questions", pd.DataFrame(rows))
    rows = []
    for key, g in pd.read_csv(HERE / "unplanned_by_anchor_age.csv").groupby(["analysis", "task", "model", "training", "anchor_age"], sort=False):
        rows.append({"Test": key[0], "Task": key[1], "Model": key[2], "Training": LOOK[key[3]][0], "Anchor age": key[4].replace("-", "–"), "Questions": f"{g.questions.mean():.0f}",
                     "Correct %, mean": f"{100 * g.accuracy.mean():.1f}", "Range of seeds": f"{100 * g.accuracy.min():.1f}–{100 * g.accuracy.max():.1f}"})
    write_table("unplanned_anchor_age", pd.DataFrame(rows))


if __name__ == "__main__":
    ps.set_style()
    fig_draws()
    fig_original_rn()
    fig_questions()
    fig_unplanned()
    tables()
    print("saved: figures/ and tables/")
