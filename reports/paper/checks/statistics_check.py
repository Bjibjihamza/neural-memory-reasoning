"""Second computation of the statistics: story intervals, crossed bootstraps, Holm values, verdicts of every draw, answers O1 to O3.

python reports/paper/checks/statistics_check.py      needs only NumPy, SciPy and pandas; writes statistics_check.csv

It reads the raw predictions and the story of each question. It imports no code of the project. The CSV files of the analysis are read
only at the end, for the comparison. The bootstraps are not replayed: other generator (Philox), other method (indices are drawn one by
one, the analysis draws tables of counts), other seeds, more repetitions. So the limits cannot be identical. The accepted difference is
5 standard errors of a percentile of 10,000 draws (0.0267 standard deviations each, normal approximation), combined with our own error.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD, NEW = ROOT / "outputs/predictions/lab09_final/test", ROOT / "outputs/predictions/lab12_followup"
SEEDS, TASKS = range(42, 47), ("QA1", "QA2", "QA3")
OURS, THEIRS = 40_000, 10_000
generator = np.random.Generator(np.random.Philox(20261227))

# ---------------------------------------------------------------- 1. from predictions to sums for each story
story = {}
for task in TASKS:
    names = [e["source_story"] for e in json.loads((ROOT / f"data/distractors/{task}_test_seed42.json").read_text(encoding="utf-8"))["levels"]["0"]]
    number = {name: i for i, name in enumerate(dict.fromkeys(names))}
    story[task] = np.array([number[name] for name in names])
size = {task: np.array([(story[task] == s).sum() for s in range(story[task].max() + 1)]) for task in TASKS}


def per_story(correct, task):
    total = np.zeros(len(size[task]))
    np.add.at(total, story[task], correct.astype(float))
    return total


names = [f"{t}_{m}_{r}" for t in TASKS for m in ("1-hop", "2-hop", "3-hop") for r in ("standard", "random_age", "original_rn")]
single, twenty = {}, {}  # name, condition, budget -> correct answers: seed x story, and seed x draw x story
for name in names:
    folder = NEW / "original_rn" if name.endswith("original_rn") else OLD
    if not (folder / f"{name}_seed42.npz").exists():
        continue
    for seed in SEEDS:
        with np.load(folder / f"{name}_seed{seed}.npz") as f:
            for c, n in ((c, n) for c in ("distractors", "age_shift") for n in (0, 5, 10, 20)):
                single.setdefault((name, c, n), []).append(per_story(f[f"{c}_{n}_prediction"] == f["answers"], name[:3]))
draws = [np.load(NEW / f"draw{d}.npz") for d in range(101, 121)]
for name, c, n in single:
    if c == "distractors" or n:
        twenty[name, c, n] = np.array([[per_story(f[f"{name}_seed{s}|{c}|{n}"] == f[f"{name[:3]}|answers"], name[:3]) for f in draws] for s in SEEDS])
single = {k: np.array(v) for k, v in single.items()}


# ---------------------------------------------------------------- 2. the quantities, as {task: difference of correct answers}
def drop(source, name, n=20):
    return source[name, "distractors", 0] - source[name, "distractors", n]


def age(source, name, n=20):
    return source[name, "distractors", 0] - source[name, "age_shift", n]


def content(source, name, n=20):
    return source[name, "age_shift", n] - source[name, "distractors", n]


def hypotheses(source, clean):
    s, r = "standard", "random_age"
    gain = lambda t: {t: source[f"{t}_3-hop_{r}", "distractors", 20] - source[f"{t}_3-hop_{s}", "distractors", 20]}  # noqa: E731
    first = {"P": {"QA2": content(source, f"QA2_3-hop_{s}")}}
    for letter, t in (("a", "QA2"), ("b", "QA3")):
        first[f"H1{letter}"] = {t: clean[f"{t}_3-hop_{s}", "distractors", 0] - clean[f"{t}_1-hop_{s}", "distractors", 0]}
    return {**first, "H2a": {"QA2": drop(source, f"QA2_3-hop_{s}")}, "H2b": {"QA3": drop(source, f"QA3_3-hop_{s}")},
            "H3": {"QA1": age(source, f"QA1_3-hop_{s}"), "QA2": -age(source, f"QA2_3-hop_{s}")},
            "H4a": gain("QA1"), "H4b": gain("QA2"), "H4c": gain("QA3"), "H5": {"QA2": drop(source, f"QA2_2-hop_{s}") - drop(source, f"QA2_3-hop_{s}")}}


MINIMUM = {"P": 5, "H1a": 20, "H1b": 20, "H2a": 5, "H2b": 5, "H3": 10, "H4a": 5, "H4b": 5, "H4c": 5, "H5": 5}
questions = {task: size[task].sum() for task in TASKS}


def story_bootstrap(parts, repetitions=OURS):
    """``parts``: {task: value of each story, averaged over models}. Stories are drawn one by one, each task alone."""
    result = np.zeros(repetitions)
    for task, value in parts.items():
        for start in range(0, repetitions, 2000):
            chosen = generator.integers(len(value), size=(2000, len(value)))
            result[start:start + 2000] += 100 * np.take(value, chosen).sum(1) / np.take(size[task], chosen).sum(1)
    return result


def crossed_bootstrap(parts, repetitions=OURS):
    """Five seeds, 20 draws and the stories are drawn together. The same seeds and draws serve both tasks."""
    result = np.zeros(repetitions)
    seeds, chosen_draws = generator.integers(5, size=(repetitions, 5)), generator.integers(20, size=(repetitions, 20))
    for task, cube in parts.items():
        for b in range(repetitions):
            stories = generator.integers(cube.shape[2], size=cube.shape[2])
            table = cube[:, :, stories].sum(axis=2)  # seed x draw
            result[b] += 100 * table[np.ix_(seeds[b], chosen_draws[b])].mean() / size[task][stories].sum()
    return result


def describe(parts):
    """Mean, seed interval and p-value of {task: seed x story}, and the bootstrap over stories."""
    values = sum(100 * v.sum(axis=1) / questions[t] for t, v in parts.items())
    half = stats.t.ppf(0.975, 4) * values.std(ddof=1) / 5**0.5
    return {"values": values, "mean": values.mean(), "seed_low": values.mean() - half, "seed_high": values.mean() + half,
            "p": stats.ttest_1samp(values, 0).pvalue, "stories": story_bootstrap({t: v.mean(axis=0) for t, v in parts.items()})}


def holm(p):
    order, corrected, highest = sorted(p, key=p.get), {}, 0
    for i, key in enumerate(order):
        highest = max(highest, min(1, p[key] * (len(p) - i)))
        corrected[key] = highest
    return corrected


def verdicts(info):
    corrected, labels = holm({k: v["p"] for k, v in info.items() if k != "P"}), {}
    for name, v in info.items():
        good = v["mean"] >= MINIMUM[name] - 1e-9 and v["values"].min() > 1e-9 and v["seed_low"] > 0 and np.percentile(v["stories"], 2.5) > 0
        good = good and (name == "P" or corrected[name] < 0.05)
        labels[name] = "supported" if good else "not supported" if v["seed_high"] < MINIMUM[name] else "inconclusive"
    return labels, corrected


# ---------------------------------------------------------------- 3. comparison with the files of the analysis
rows, wrong = [], []


def note(source, quantity, what, ours, theirs, allowed):
    good = ours == theirs if isinstance(ours, str) else abs(ours - theirs) <= allowed
    rows.append({"source": source, "quantity": quantity, "statistic": what, "second computation": ours if isinstance(ours, str) else round(float(ours), 4),
                 "analysis": theirs if isinstance(theirs, str) else round(float(theirs), 4), "allowed difference": allowed, "agrees": bool(good)})
    if not good:
        wrong.append(rows[-1])


def compare_limits(source, quantity, kind, sample, row):
    allowed = round(5 * 0.0267 * sample.std() * (1 + THEIRS / OURS) ** 0.5 + 1e-6, 4)
    for limit, percent in (("low", 2.5), ("high", 97.5)):
        note(source, quantity, f"{kind}_{limit}", np.percentile(sample, percent), 100 * row[f"{kind}_{limit}"], allowed)


def compare_all(source, quantity, info, row):
    for column in ("mean", "seed_low", "seed_high"):
        note(source, quantity, column, info[column], 100 * row[column], 1e-6)
    compare_limits(source, quantity, "story", info["stories"], row)


# the ten hypotheses of the main study
table = pd.read_csv(ROOT / "experiments/lab09/hypotheses.csv").set_index("hypothesis")
info = {k: describe(v) for k, v in hypotheses(single, single).items()}
labels, corrected = verdicts(info)
for name, v in info.items():
    compare_all("main study", name, v, table.loc[name])
    note("main study", name, "verdict", labels[name], table.loc[name, "verdict"], 0)
    if name != "P":
        note("main study", name, "p_holm", corrected[name], table.loc[name, "p_holm"], 1e-6)

# twenty new draws, averaged inside each seed
table = pd.read_csv(ROOT / "experiments/lab12_followup/draws.csv").set_index("quantity")
cubes = hypotheses(twenty, {k: v[:, None].repeat(20, axis=1) for k, v in single.items()})
info = {k: describe({t: c.mean(axis=1) for t, c in v.items()}) for k, v in cubes.items()}
averaged, corrected = verdicts(info)

# each draw alone
each = pd.read_csv(ROOT / "experiments/lab12_followup/draws_each.csv").set_index(["quantity", "draw"])
alone, closest = {name: [] for name in cubes}, {}
for d in range(20):
    one = {k: describe({t: c[:, d] for t, c in v.items()}) for k, v in cubes.items()}
    label, _ = verdicts(one)
    for name, v in one.items():
        alone[name].append(label[name])
        closest[name] = min(closest.get(name, 99), abs(np.percentile(v["stories"], 2.5)))
        if not name.startswith("H1"):
            note("each draw", f"{name}, draw {101 + d}", "mean", v["mean"], 100 * each.loc[(name, 101 + d), "mean"], 1e-6)
            note("each draw", f"{name}, draw {101 + d}", "verdict", label[name], each.loc[(name, 101 + d), "verdict"], 0)
main_labels = pd.read_csv(ROOT / "experiments/lab09/hypotheses.csv").set_index("hypothesis").verdict
for name, cube in cubes.items():
    if name.startswith("H1"):
        continue
    row = table.loc[name]
    compare_all("20 draws", name, info[name], row)
    compare_limits("20 draws", name, "crossed", crossed_bootstrap(cube), row)
    note("20 draws", name, "p_holm", corrected[name] if name != "P" else 0, row.p_holm if name != "P" else 0, 1e-6)
    same = sum(v == main_labels[name] for v in alone[name])
    note("20 draws", name, "draws with the original label", same, row.draws_with_lab09_label, 0)
    reading = "not stable" if averaged[name] != main_labels[name] else "stable" if same >= 16 else "partly stable"
    note("20 draws", name, "averaged label", averaged[name], row.averaged_label, 0), note("20 draws", name, "reading", reading, row.stability, 0)
for quantity in table.index[table.index.str.startswith("age-content")]:
    _, task, model, level = quantity.split()
    cube = age(twenty, f"{task}_{model}_standard", int(level[2:])) - content(twenty, f"{task}_{model}_standard", int(level[2:]))
    v = describe({task: cube.mean(axis=1)})
    compare_all("20 draws", quantity, v, table.loc[quantity])
    compare_limits("20 draws", quantity, "crossed", crossed_bootstrap({task: cube}), table.loc[quantity])
    same = int((cube.sum(axis=2) > 0).all(axis=0).sum())
    good = v["values"].min() > 0 and v["seed_low"] > 0 and np.percentile(v["stories"], 2.5) > 0
    note("20 draws", quantity, "draws with the original label", same, table.loc[quantity, "draws_with_lab09_label"], 0)
    note("20 draws", quantity, "reading", "not stable" if not good else "stable" if same >= 16 else "partly stable", table.loc[quantity, "stability"], 0)

# original RN: O1 to O3 with the original draw and with the mean of the new draws
table = pd.read_csv(ROOT / "experiments/lab12_followup/original_rn.csv")
for source, data in (("draw 42", single), ("mean of 20 new draws", {k: v.mean(axis=1) for k, v in twenty.items()})):
    info = {}
    for task in TASKS:
        rn, no = f"{task}_3-hop_original_rn", f"{task}_3-hop_standard"
        info["O1", task] = describe({task: age(data, rn)})
        info["O2", task] = describe({task: age(data, no) - age(data, rn)})
        info["O3", task] = describe({task: age(data, rn) - content(data, rn)})
    corrected = holm({k: v["p"] for k, v in info.items() if k[0] != "O1"})
    for (question, task), v in info.items():
        row = table[(table.distractors == source) & (table.question == question) & (table.task == task)].iloc[0]
        low, high = np.percentile(v["stories"], [2.5, 97.5])
        lower, upper = min(low, v["seed_low"]), max(high, v["seed_high"])
        if question == "O1":
            answer = "at least 5" if lower > 5 else "below 5" if upper < 5 else "inconclusive"
        else:
            significant = corrected[question, task] < 0.05
            answer = "yes" if lower > 0 and v["values"].min() > 0 and significant else "opposite" if upper < 0 and significant else "inconclusive"
            note(source, f"{question} {task}", "p_holm", corrected[question, task], row.p_holm, 1e-6)
        assert data[f"{task}_3-hop_original_rn", "distractors", 0].sum() / 5 / questions[task] >= 0.8
        compare_all(source, f"{question} {task}", v, row)
        note(source, f"{question} {task}", "answer", answer, row.answer, 0)

result = pd.DataFrame(rows)
result.to_csv(HERE / "statistics_check.csv", index=False)
print(result.groupby(["source", "statistic"], sort=False).agrees.agg(["sum", "size"]).to_string())
print("labels over the 20 draws:", {k: dict(pd.Series(v).value_counts()) for k, v in alone.items() if k in ("P", "H3", "H5")})
print("smallest distance of a lower story limit from 0, over the draws:", {k: round(float(v), 2) for k, v in closest.items() if not k.startswith("H1")})
print(f"{len(result)} statistics computed a second time; wrong: {wrong or 'none'}")
sys.exit(bool(wrong))
