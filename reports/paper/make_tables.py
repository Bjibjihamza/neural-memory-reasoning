"""Tables and result numbers of the paper, from the saved CSV files. Trains nothing.

python reports/paper/make_tables.py

Writes tables/tab*.tex (only the rows and rules; captions are in floats/) and tables/numbers.tex (\\res{...}).
"""
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
OUT = HERE / "tables"
TASKS, SEEDS = ["QA1", "QA2", "QA3"], [42, 43, 44, 45, 46]
RN = {"standard": r"\noRN", "random_age": r"\extRN"}
RN_KEY = {"standard": "no", "random_age": "ext"}
MODELS = ["BoW", "1-hop", "2-hop", "3-hop"]
NOTE = "% Written by make_tables.py. Do not edit by hand.\n"


def minus(text):
    return text.replace("-", r"$-$")


def number(value, digits=1):
    """Rounded half up, as a reader does by hand (6.35 gives 6.4)."""
    rounded = Decimal(repr(round(float(value), 9))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return minus(f"{rounded + 0:.{digits}f}")


def pm(values):
    return rf"{100 * values.mean():.1f} $\pm$ {100 * values.std():.1f}"


def p_value(p):
    return r"$<$ 0.001" if p < 0.001 else f"{p:.3f}"


def table(name, columns, header, body):
    """``body``: list of rows (lists of cells); None draws a rule."""
    lines = [NOTE + rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule"]
    lines += [h if h.startswith("\\cmidrule") else h + r" \\" for h in header]
    lines.append(r"\midrule")
    lines += [r"\midrule" if row is None else " & ".join(row) + r" \\" for row in body]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


results = pd.read_csv(EXP / "lab09/results_test.csv")
numbers = {}


def method_numbers():
    """Coverage of ages by extended-RN training, from checks/method_facts.py, and the 2-hop development runs."""
    facts = pd.read_csv(HERE / "checks/method_facts.csv")
    for task in TASKS:
        of = lambda name: facts[(facts.fact == name) & (facts.task == task)].value  # noqa: E731
        oldest = of("extended-RN, times the oldest age was presented")
        numbers[f"cov.oldest.{task}.min"], numbers[f"cov.oldest.{task}.max"] = f"{oldest.min():,.0f}", f"{oldest.max():,.0f}"
        numbers[f"cov.pattern.{task}"] = number(100 * of("extended-RN, share of test age patterns also in training, N=20").mean())
        numbers[f"new.{task}"] = number(100 * of("new age for no-RN, share of original sentences, N=20").iloc[0], 0)
    two = pd.read_csv(EXP / "diagnostics/results/two_hop_dev.csv").groupby("task").val_accuracy
    numbers["dev2.QA2.min"], numbers["dev2.QA2.max"] = (number(100 * v) for v in (two.min()["QA2"], two.max()["QA2"]))
    a, b, c = (number(100 * v) + r"\%" for v in two.get_group("QA3"))
    numbers["dev2.QA3.list"] = f"{a}, {b}, and {c}"


def data_table():
    d = pd.read_csv(EXP / "lab09/data_test.csv").set_index("task")
    mean_length = {}
    stories = pd.read_csv(HERE / "figures/data/story_statistics.csv")
    for task in TASKS:
        part = stories[(stories.task == task) & (stories.measure == "sentences, training")]
        mean_length[task] = (part.value * part["count"]).sum() / part["count"].sum()
    body = [["Training questions"] + ["9,000"] * 3, ["Validation questions"] + ["1,000"] * 3, ["Test questions"] + ["1,000"] * 3, None,
            ["Supporting facts", "1", "2", "3"], ["Sentences, training mean"] + [f"{mean_length[t]:.1f}" for t in TASKS], None,
            ["Eligible test questions"] + [f"{d.eligible[t]:,}" for t in TASKS],
            ["Test questions, story cut"] + [str(d.stories_cut_to_memory[t]) for t in TASKS],
            ["Test questions seen in training"] + [str(d.also_in_training[t]) for t in TASKS]]
    table("tab01_data", "lrrr", [" & QA1 & QA2 & QA3"], body)
    for t in TASKS:
        numbers[f"eligible.{t}"] = f"{d.eligible[t]:,}"


def setup_table():
    body = [["Embedding size", "32"], ["Memory limit", r"50 sentences $+\,\budget$"], ["Ages in $\\ageA$ and $\\ageC$", "70"],
            [r"Parameters, \memnn", "8,192 / 9,984 / 10,112"], [r"Parameters, \BoW", "2,016 / 3,360 / 3,456"], None,
            ["Optimizer", "SGD, batch size 32"], ["Learning rate", "0.01, halved every 25 epochs"], ["Epochs", "60"],
            ["Gradient norm", "at most 40"], ["Selected epoch", "lowest clean validation loss"], None,
            ["Empty ages, \\noRN", "0"], ["Empty ages, \\extRN", "0 to 20, uniform"], ["Training seeds", "42 to 46"], ["Final runs", "85"]]
    table("tab02_setup", "ll", ["Setting & Value"], body)


def accuracy_table():
    r = results.set_index(["task", "training", "model", "condition", "level"]).sort_index()
    learned = results.groupby(["task", "training", "model"]).converged.all()
    body = []
    for task in TASKS:
        body.append(None) if body else None
        for training in RN:
            for model in MODELS:
                if (task, training, model) not in learned.index:
                    continue
                mark = "" if learned[task, training, model] else r"\,$^\dagger$"
                name = r"\BoW" if model == "BoW" else model
                values = [r.loc[(task, training, model, "distractors", n), "accuracy"] for n in (0, 5, 10, 20)]
                age = r.loc[(task, training, model, "age_shift", 20), "accuracy"] if model != "BoW" else None
                body.append([task, RN[training] if model != "BoW" else "--", name + mark] + [pm(v) for v in values] + ["--" if age is None else pm(age)])
                key = f"{task}.{model}.{RN_KEY[training]}"
                for n, v in zip((0, 5, 10, 20), values):
                    numbers[f"acc.{key}.{n}"], numbers[f"sd.{key}.{n}"] = f"{100 * v.mean():.1f}", f"{100 * v.std():.1f}"
                if age is not None:
                    numbers[f"acc.{key}.age20"] = f"{100 * age.mean():.1f}"
    table("tab03_accuracy", "lllrrrrr", [r" & & & \multicolumn{4}{c}{Distractor budget $\budget$} & Age-only", r"\cmidrule(lr){4-7}",
                                         r"Task & Training & Model & 0 (clean) & 5 & 10 & 20 & $\budget=20$"], body)


def hypothesis_table():
    names = {"P": r"Content contrast, \hop{3}, QA2", "H1a": r"Clean accuracy, \hop{3} $-$ \hop{1}, QA2\,$^*$", "H1b": r"Clean accuracy, \hop{3} $-$ \hop{1}, QA3\,$^*$",
             "H2a": r"Total drop, \hop{3}, QA2", "H2b": r"Total drop, \hop{3}, QA3", "H3": r"Age contrast, \hop{3}, QA1 $-$ QA2",
             "H4a": r"\extRN{} $-$ \noRN, \hop{3}, QA1\,$^*$", "H4b": r"\extRN{} $-$ \noRN, \hop{3}, QA2", "H4c": r"\extRN{} $-$ \noRN, \hop{3}, QA3",
             "H5": r"Total drop, \hop{2} $-$ \hop{3}, QA2"}
    t = pd.read_csv(EXP / "lab11/results/hypothesis_table.csv").set_index("hypothesis")
    body = []
    for name, text in names.items():
        h = t.loc[name]
        cells = {k: number(100 * h[k]) for k in ("mean", "seed_low", "seed_high", "story_low", "story_high")}
        holm = "--" if pd.isna(h.p_holm) else p_value(h.p_holm)
        body.append([name, text, rf"$\geq$ {100 * h.minimum:.0f}", cells["mean"], f"[{cells['seed_low']}, {cells['seed_high']}]",
                     f"[{cells['story_low']}, {cells['story_high']}]", p_value(h.p), holm, h.verdict])
        for k, v in cells.items():
            numbers[f"{name}.{k}"] = v
        numbers[f"{name}.p"], numbers[f"{name}.holm"], numbers[f"{name}.verdict"] = p_value(h.p), holm, h.verdict
        if name == "P":
            body.append(None)
    table("tabA1_hypotheses", "llrrrrrrl", [r" & Comparison & Min. & Mean & 95\% seeds & 95\% stories & $p$ & $p$, Holm & Verdict"], body)


def seeds_table():
    """Second part of Table A1: the difference of every hypothesis in every seed."""
    t = pd.read_csv(EXP / "lab09/hypotheses.csv").set_index("hypothesis")
    values = {name: [100 * float(v) for v in t["values"][name].split()] for name in t.index}
    for name, row in values.items():
        assert len(row) == 5 and abs(sum(row) / 5 - 100 * t["mean"][name]) < 0.0051  # the file keeps 0.01 points
        numbers[f"{name}.sd"] = number(100 * t["sd"][name])
        for seed, value in zip(SEEDS, row):
            numbers[f"{name}.s{seed}"] = number(value)
    table("tabA1_by_seed", "l" + "r" * len(values), ["Seed & " + " & ".join(values)],
          [[str(seed)] + [number(values[name][i]) for name in values] for i, seed in enumerate(SEEDS)])


def result_numbers():
    """Numbers for Sections 6 and 7: contrasts of every model and budget, single seeds, runs, sensitivity of P."""
    effects = pd.read_csv(EXP / "lab09/effects.csv")
    for (task, model, training, level), part in effects.groupby(["task", "model", "training", "level"]):
        assert len(part) == 5
        for column, name in (("total_drop", "total"), ("age_part", "age"), ("content_part", "content")):
            key = f"{name}.{task}.{model}.{RN_KEY[training]}.{level}"
            numbers[key] = number(100 * part[column].mean())
            numbers[f"{key}.min"], numbers[f"{key}.max"] = number(100 * part[column].min()), number(100 * part[column].max())
    learned = effects[(effects.training == "standard") & ~((effects.model == "1-hop") & (effects.task != "QA1"))]
    difference = 100 * (learned.age_part - learned.content_part)
    assert len(learned) == 75 and (difference > 0).all()  # "in every seed and at every budget"
    numbers["age_minus_content.min"] = number(difference.min())
    clean = results[(results.condition == "distractors") & (results.model == "3-hop")]
    for _, r in clean.iterrows():
        numbers[f"seedacc.{r.task}.3-hop.{RN_KEY[r.training]}.{r.level}.s{r.seed}"] = number(100 * r.accuracy)
    for (task, training), part in clean[clean.level == 0].groupby(["task", "training"]):
        numbers[f"allq.{task}.3-hop.{RN_KEY[training]}"] = number(100 * part.clean_accuracy_all_questions.mean())
    runs = pd.read_csv(EXP / "lab09/runs.csv")
    numbers["runs.completed"], numbers["runs.notlearned"] = str((runs.status == "completed").sum()), str((~runs.converged).sum())
    without = pd.read_csv(EXP / "lab11/results/posthoc_P_without_one_seed.csv")
    for _, r in without.iterrows():
        for column in ("mean", "low", "high"):
            numbers[f"P.without{int(r['without seed'])}.{column}"] = number(r[column])
    both = pd.read_csv(EXP / "lab11/results/posthoc_P_three_intervals.csv").iloc[2]
    numbers["P.both.low"], numbers["P.both.high"] = number(both.low), number(both.high)


def posthoc_numbers():
    """Numbers for Section 8, from the saved Lab 10 results and checks/posthoc_facts.py."""
    folder = EXP / "lab10/results"

    def put(key, values):
        numbers[key], numbers[f"{key}.min"], numbers[f"{key}.max"] = (number(100 * v) for v in (values.mean(), values.min(), values.max()))

    gaps = pd.read_csv(folder / "posthoc_test_interventions.csv")
    for (task, training, where, amount), part in gaps.groupby(["task", "training", "where", "amount"]):
        assert len(part) == 5
        put(f"gap.{task}.{RN_KEY[training]}.{where}.{amount}", part.accuracy)
    wide = gaps.pivot(index=["task", "training", "amount", "seed"], columns="where", values="accuracy")
    for (task, training, amount), part in (wide.before - wide.after).groupby(level=[0, 1, 2]):
        put(f"gapdiff.{task}.{RN_KEY[training]}.{amount}", part)
    steps = pd.read_csv(folder / "posthoc_test_accuracy_by_anchor_age_qa2.csv")
    for (gap, age), part in steps.groupby(["gap", "anchor age"]):
        put(f"step.gap{gap}.age{age}", part.accuracy)
    known = pd.read_csv(folder / "known_or_new_anchor_age.csv")
    for (task, training), part in known.groupby(["task", "training"]):
        put(f"knownage.{task}.{RN_KEY[training]}", part["accuracy, known age"])
        put(f"newage.{task}.{RN_KEY[training]}", part["accuracy, new age"])
    scores = pd.read_csv(folder / "recency_curves.csv")
    scores = scores[scores.hop == 1]
    for (task, training, age), part in scores[scores.age <= 30].groupby(["task", "training", "age"]):
        numbers[f"score.{task}.{RN_KEY[training]}.{age}"] = number(part.score.mean())
    qa1 = scores[(scores.task == "QA1") & (scores.training == "standard")]
    numbers["score.QA1.no.5to9"], numbers["score.QA1.no.10to29"] = (
        number(qa1[qa1.age.between(*ages)].score.mean() + 0.0) for ages in ((5, 9), (10, 29)))
    counts = pd.read_csv(folder / "age_counts.csv")
    for _, row in counts[counts.age.isin([4, 5])].iterrows():
        numbers[f"count.{row.task}.{row.age}"], numbers[f"anchorcount.{row.task}.{row.age}"] = f"{row['any sentence']:,}", f"{row.anchor:,}"
    attention = pd.read_csv(folder / "attention_by_kind.csv")
    for (task, training, level), part in attention[attention.hop == 1].groupby(["task", "training", "ages of level"]):
        put(f"att.{task}.{RN_KEY[training]}.{level}.anchor", part.anchor)
        put(f"att.{task}.{RN_KEY[training]}.{level}.same", part["same object"])
    test = pd.read_csv(folder / "posthoc_test_attention_qa2.csv")
    put("atttest.0", test["normal ages"])
    put("atttest.20", test["ages of level 20"])
    found = pd.read_csv(folder / "retrieval_qa2.csv")
    found = found[found.training == "standard"]
    shifted = found[found.condition == "age shift"]
    put("found.share", shifted["hop 1 finds anchor"])
    put("found.yes", shifted["accuracy if found"])
    put("found.no", shifted["accuracy if not found"])
    for _, row in found[found.condition == "distractors"].iterrows():
        numbers[f"ondistractors.s{row.seed}"] = number(100 * row["distractors, hop 3"])
    errors = pd.read_csv(folder / "errors.csv")
    errors = errors[errors.training == "standard"]
    reference = pd.read_csv(HERE / "checks/posthoc_facts.csv").set_index("task")["wrong places where the same person has been"]
    for task, part in errors.groupby("task"):
        same = part[part.error == "another place of the same person"]["count"].sum()
        numbers[f"err.{task}.total"], numbers[f"err.{task}.same"] = f"{part['count'].sum():,}", number(100 * same / part["count"].sum(), 0)
        numbers[f"err.{task}.reference"] = number(100 * reference[task], 0)
    tables = pd.read_csv(folder / "one_table_qa2.csv")
    for (training, ages), part in tables.groupby(["training", "ages"]):
        name = {"normal ages": "none", "shifted, both tables": "both", "shifted in T_A only": "A", "shifted in T_C only": "C"}[ages]
        put(f"onetable.{RN_KEY[training]}.{name}", part.accuracy)


def reference_numbers():
    """The rule "last location mentioned", from checks/reference_facts.py."""
    for _, row in pd.read_csv(HERE / "checks/reference_facts.csv").iterrows():
        numbers[f"last.{row.task}.{row.level}"] = number(100 * row["last location is correct"])
        numbers[f"lastshare.{row.task}.{row.level}"] = number(100 * row["1-hop no-RN answers with it"])


def appendix_numbers():
    """Validation values of the gaps, and the effect of H in development, for the appendices."""
    gaps = pd.read_csv(EXP / "lab10/results/interventions.csv")
    for (task, training, where, amount), part in gaps.groupby(["task", "training", "where", "amount"]):
        numbers[f"valgap.{task}.{RN_KEY[training]}.{where}.{amount}"] = number(100 * part.accuracy.mean())
    runs = pd.read_csv(EXP / "diagnostics/results/convergence.csv")
    runs = runs[(runs.model == "3-hop") & (runs.training == "standard") & (runs.optimizer == "sgd")]
    for (task, matrix), part in runs.groupby(["task", "hop_matrix"]):
        numbers[f"devH.{task}.{'yes' if matrix else 'no'}"] = number(100 * part.val_accuracy.mean())


def parts_table():
    t = pd.read_csv(EXP / "lab11/results/three_hop_parts_by_seed.csv")
    body = []
    for task in TASKS:
        body.append(None) if body else None
        for training in RN:
            part = t[(t.task == task) & (t.training == training)].set_index("seed").loc[SEEDS]
            for i, (column, name) in enumerate((("total", "total"), ("age", "age contrast"), ("content", "content contrast"))):
                body.append([task if i == 0 else "", RN[training] if i == 0 else "", name] + [number(v + 0.0 if abs(v) > 1e-9 else 0.0) for v in part[column]] + [number(part[column].mean())])
                numbers[f"{column}.{task}.3-hop.{RN_KEY[training]}"] = number(part[column].mean())
    table("tabA2_contrasts", "lllrrrrrr", [r" & & & \multicolumn{5}{c}{Seed} &", r"\cmidrule(lr){4-8}", "Task & Training & Loss at $\\budget=20$ & 42 & 43 & 44 & 45 & 46 & Mean"], body)


def sensitivity_table():
    three = pd.read_csv(EXP / "lab11/results/posthoc_P_three_intervals.csv")
    without = pd.read_csv(EXP / "lab11/results/posthoc_P_without_one_seed.csv")
    flip = pd.read_csv(EXP / "lab11/results/posthoc_sign_flip.csv", index_col=0)["sign-flip p"]
    mean = numbers["P.mean"]
    body = [[name, mean, f"[{number(r.low, 2)}, {number(r.high, 2)}]", p] for name, p, (_, r) in
            zip(("Seeds (frozen)", "Stories (frozen)", "Seeds and stories"), (numbers["P.p"], "--", "--"), three.iterrows())]
    body.insert(2, None)
    body += [[f"Without seed {int(r['without seed'])}", number(r["mean"]), f"[{number(r.low, 2)}, {number(r.high, 2)}]", p_value(r.p)] for _, r in without.iterrows()]
    body.append(["Sign-flip test", mean, "--", f"{flip['P']:.4f}"])
    table("tabA3_sensitivity", "lrrr", [r"Analysis of P & Mean & 95\% interval & $p$"], body)


def claims_table():
    texts = {"C1": ("QA2, before $-$ after, gap 5", r"each seed $\geq$ 20"), "C2": (r"Same, \extRN", r"$\leq$ 5"), "C3": ("QA2, anchor age 4 $-$ age 5", r"$\geq$ 15"),
             "C4": ("Oldest anchor, clean (age)", r"$\leq$ 4"), "C5": ("QA1, gap 10 $-$ gap 5", r"$\geq$ 10"), "C6": ("QA3, before $-$ after, gap 5", r"$\geq$ 5"),
             "C7": ("QA2, attention lost by anchor", r"$\geq$ 20")}
    t = pd.read_csv(EXP / "lab10/results/posthoc_test_claims.csv").set_index("claim")
    assert t.held.all()
    body = []
    for claim, (text, limit) in texts.items():
        value = f"{t.value[claim]:.0f}" if claim == "C4" else number(100 * t.value[claim])
        body.append([claim, text, limit, value])
        numbers[f"{claim}.value"] = value
    table("tabA4_claims", "llrr", ["& Claim & Limit & Test"], body)


def attention_table():
    t = pd.read_csv(EXP / "lab10/results/attention_by_kind.csv")
    kinds = ["anchor", "other support", "same object", "same person, move", "other"]
    mean = t.groupby(["task", "training", "ages of level", "hop"])[kinds].mean()
    body = []
    for task in TASKS:
        body.append(None) if body else None
        for training in RN:
            for level in (0, 20):
                for hop in (1, 2, 3):
                    cells = [f"{100 * v:.0f}" if not (task == "QA1" and k in ("other support", "same object")) else "--" for k, v in mean.loc[(task, training, level, hop)].items()]
                    body.append([task if training == "standard" and level == 0 and hop == 1 else "", RN[training] if level == 0 and hop == 1 else "",
                                 ("normal" if level == 0 else "age-only") if hop == 1 else "", str(hop)] + cells)
    table("tabA5_attention", "lllrrrrrr", ["Task & Training & Ages & Hop & Anchor & Other support & Same object & Same person, move & Other"], body)


def development_table():
    t = pd.read_csv(EXP / "diagnostics/results/convergence.csv")
    body = []
    order = [(task, model) for task in TASKS for model in ("BoW", "1-hop", "3-hop")]
    for i, (task, model) in enumerate(order):
        if i and task != order[i - 1][0]:
            body.append(None)
        group = t[(t.task == task) & (t.model == model)]
        for (h, optimizer, lr, clip, training), runs in group.groupby(["hop_matrix", "optimizer", "lr", "clip", "training"]):
            recipe = "SGD recipe" if optimizer == "sgd" else f"Adam {lr:g}" + (", clipping" if clip else "")
            v = 100 * runs.val_accuracy
            body.append([task, r"\BoW" if model == "BoW" else model, "--" if model == "BoW" else "yes" if h else "no", recipe, "--" if model == "BoW" else RN[training],
                         str(len(runs)), f"{v.min():.1f}", f"{v.mean():.1f}", f"{v.max():.1f}"])
    assert sum(int(row[5]) for row in body if row) == len(t) == 132
    table("tabA6_development", "lllllrrrr", [r" & & & & & & \multicolumn{3}{c}{Clean validation accuracy}", r"\cmidrule(l){7-9}", r"Task & Model & $\matH$ & Optimizer & Training & Runs & Min. & Mean & Max."], body)


def published_table():
    clean = 100 * (1 - results[(results.condition == "distractors") & (results.level == 0)].groupby(["model", "training", "task"]).clean_accuracy_all_questions.mean())
    ours = lambda model, training: [f"{abs(clean[model, training, t]):.1f}" for t in TASKS]  # noqa: E731
    # Sukhbaatar et al. (2015), Table 3, 10k training questions, read in the PDF
    body = [["3 hops, BoW sentences", "0.0", "0.6", "17.8"], ["3 hops, PE, LS, RN", "0.0", "0.3", "9.3"], ["1 hop, PE, LS, joint", "0.0", "62.0", "80.0"], None,
            [r"Ours, \hop{3}, \noRN"] + ours("3-hop", "standard"), [r"Ours, \hop{3}, \extRN"] + ours("3-hop", "random_age"), [r"Ours, \hop{1}, \noRN"] + ours("1-hop", "standard")]
    table("tabA7_published", "lrrr", [r"Test error (\%) & QA1 & QA2 & QA3"], body)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (method_numbers, data_table, setup_table, accuracy_table, hypothesis_table, seeds_table, result_numbers, posthoc_numbers, reference_numbers, appendix_numbers, parts_table, sensitivity_table, claims_table, attention_table, development_table, published_table):
        draw()
    lines = [NOTE + r"% Use: \res{P.mean}. Accuracies in %, differences in pp. Keys of accuracies: acc.TASK.MODEL.no|ext.BUDGET"]
    lines += [rf"\defres{{{key}}}{{{value}}}" for key, value in sorted(numbers.items())]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(numbers), "numbers,", len(list(OUT.glob("tab*.tex"))), "tables")
