"""Independent check: recompute the main numbers of the paper from the raw predictions of the 85 final runs.

python reports/paper/checks/raw_check.py      reads outputs/predictions/lab09_final/test, writes nothing

Compared with tables/numbers.tex: every accuracy, contrast and spread over seeds, and mean, seed interval,
seed values and p-values of the ten hypotheses. Uses neither analyze.py nor the CSV files of Lab 09.
"""
import re
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "outputs/predictions/lab09_final/test"
SEEDS = range(42, 47)
printed = dict(re.findall(r"\\defres\{(.*?)\}\{(.*)\}", (HERE.parent / "tables/numbers.tex").read_text(encoding="utf-8")))
used = set(re.findall(r"\\res\{(.*?)\}", "".join(f.read_text(encoding="utf-8") for f in HERE.parent.glob("[sft]*/*.tex"))))

accuracy, files = {}, 0
for task, model, training in product(("QA1", "QA2", "QA3"), ("BoW", "1-hop", "2-hop", "3-hop"), ("standard", "random_age")):
    if not (RAW / f"{task}_{model}_{training}_seed42.npz").exists():
        continue
    for column, seed in enumerate(SEEDS):
        with np.load(RAW / f"{task}_{model}_{training}_seed{seed}.npz") as raw:
            files += 1
            for name in raw.files:
                if name.endswith("_prediction"):
                    key = (task, model, {"standard": "no", "random_age": "ext"}[training], name[:-11])
                    accuracy.setdefault(key, np.zeros(5))[column] = 100 * (raw[name] == raw["answers"]).mean()
assert files == 85


def acc(task, model, training, level, condition="distractors"):
    return accuracy[task, model, training, f"{condition}_{level}"]


def total(task, model, training="no", level=20):
    return acc(task, model, training, 0) - acc(task, model, training, level)


def age(task, model, training="no", level=20):
    return acc(task, model, training, 0) - acc(task, model, training, level, "age_shift")


def content(task, model, training="no", level=20):
    return acc(task, model, training, level, "age_shift") - acc(task, model, training, level)


checked, wrong = set(), []


def compare(key, value):
    """The printed number must be the rounded value (0.051: rounding of exact halves)."""
    if key in printed:
        text = printed[key].replace("$-$", "-").replace("$<$", "<").strip()
        good = value < float(text[1:]) if text.startswith("<") else abs(float(text) - value) <= (0.0006 if key.endswith((".p", ".holm")) else 0.051)
        checked.add(key)
        if not good:
            wrong.append((key, printed[key], value))


for task, model, training in {key[:3] for key in accuracy}:
    for level in (0, 5, 10, 20):
        compare(f"acc.{task}.{model}.{training}.{level}", acc(task, model, training, level).mean())
        compare(f"sd.{task}.{model}.{training}.{level}", acc(task, model, training, level).std(ddof=1))
        for seed, value in zip(SEEDS, acc(task, model, training, level)):
            compare(f"seedacc.{task}.{model}.{training}.{level}.s{seed}", value)
        if model != "BoW":
            compare(f"acc.{task}.{model}.{training}.age{level}", acc(task, model, training, level, "age_shift").mean())
            for name, function in (("total", total), ("age", age), ("content", content)):
                values = function(task, model, training, level)
                compare(f"{name}.{task}.{model}.{training}.{level}", values.mean())
                compare(f"{name}.{task}.{model}.{training}.{level}.min", values.min())
                compare(f"{name}.{task}.{model}.{training}.{level}.max", values.max())

differences = {
    "P": content("QA2", "3-hop"),
    "H1a": acc("QA2", "3-hop", "no", 0) - acc("QA2", "1-hop", "no", 0),
    "H1b": acc("QA3", "3-hop", "no", 0) - acc("QA3", "1-hop", "no", 0),
    "H2a": total("QA2", "3-hop"), "H2b": total("QA3", "3-hop"),
    "H3": age("QA1", "3-hop") - age("QA2", "3-hop"),
    **{f"H4{letter}": acc(task, "3-hop", "ext", 20) - acc(task, "3-hop", "no", 20) for letter, task in zip("abc", ("QA1", "QA2", "QA3"))},
    "H5": total("QA2", "2-hop") - total("QA2", "3-hop"),
}
p = {name: stats.ttest_1samp(values, 0).pvalue for name, values in differences.items()}
order, holm, largest = sorted((name for name in p if name != "P"), key=p.get), {}, 0
for rank, name in enumerate(order):
    largest = max(largest, min(1, (9 - rank) * p[name]))
    holm[name] = largest
for name, values in differences.items():
    half = stats.t.ppf(0.975, 4) * values.std(ddof=1) / np.sqrt(5)
    compare(f"{name}.mean", values.mean())
    compare(f"{name}.sd", values.std(ddof=1))
    compare(f"{name}.seed_low", values.mean() - half)
    compare(f"{name}.seed_high", values.mean() + half)
    compare(f"{name}.p", p[name])
    if name in holm:
        compare(f"{name}.holm", holm[name])
    for seed, value in zip(SEEDS, values):
        compare(f"{name}.s{seed}", value)

learned = [(t, m) for t, m in (("QA1", "1-hop"), ("QA1", "3-hop"), ("QA2", "2-hop"), ("QA2", "3-hop"), ("QA3", "3-hop"))]
margin = np.array([age(t, m, "no", n) - content(t, m, "no", n) for t, m in learned for n in (5, 10, 20)])
compare("age_minus_content.min", margin.min())
print(f"{len(checked)} numbers recomputed from {files} files, {len(checked & used)} of them used in the text; wrong: {wrong or 'none'}")
print(f"age contrast larger in {(margin > 0).sum()} of {margin.size} comparisons")
print("used in the text, not covered here:", sorted({k.split('.')[0] for k in used - checked}))
