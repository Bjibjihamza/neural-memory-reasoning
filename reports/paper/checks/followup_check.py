"""Independent check: recompute the printed follow-up numbers from the raw predictions of Lab 12.8.

python reports/paper/checks/followup_check.py      writes nothing

Compared with tables/numbers.tex: accuracies, contrasts, O1 to O3 (mean, seed interval, seeds, Holm), the eight quantities and the
15 margins over 20 draws, the random questions, and the unplanned groups by anchor age. Uses no CSV file and no analysis code of the follow-up.
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NEW, OLD = ROOT / "outputs/predictions/lab12_followup", ROOT / "outputs/predictions/lab09_final/test"
SEEDS, TASKS = range(42, 47), ("QA1", "QA2", "QA3")
LONG = {"no": "standard", "orig": "original_rn", "ext": "random_age"}
printed = dict(re.findall(r"\\defres\{(.*?)\}\{(.*)\}", (HERE.parent / "tables/numbers.tex").read_text(encoding="utf-8")))
used = set(re.findall(r"\\res\{(.*?)\}", "".join(f.read_text(encoding="utf-8") for f in HERE.parent.glob("[sft]*/*.tex"))))
checked, wrong = set(), []


def compare(key, value, digits=1):
    text = printed[key].replace("$-$", "-").replace("$<$", "<").strip()
    good = value < float(text[1:]) if text.startswith("<") else abs(float(text) - value) <= 0.51 * 10**-digits
    checked.add(key)
    if not good:
        wrong.append((key, printed[key], value))


def interval(v):
    return stats.t.interval(0.95, 4, v.mean(), stats.sem(v))


raw = {}
for task in TASKS:
    for training in LONG:
        for seed in SEEDS:
            with np.load((NEW / "original_rn" if training == "orig" else OLD) / f"{task}_3-hop_{LONG[training]}_seed{seed}.npz") as f:
                raw[task, training, seed] = {k[:-11]: f[k] == f["answers"] for k in f.files if k.endswith("_prediction")}


def acc(task, training, condition, level):
    return 100 * np.array([raw[task, training, s][f"{condition}_{level}"].mean() for s in SEEDS])


clean = lambda t, r: acc(t, r, "distractors", 0)  # noqa: E731
age = lambda t, r, n=20: clean(t, r) - acc(t, r, "age_shift", n)  # noqa: E731
content = lambda t, r, n=20: acc(t, r, "age_shift", n) - acc(t, r, "distractors", n)  # noqa: E731

# ---- original RN, original draw
for t in TASKS:
    for n in (0, 5, 10, 20):
        compare(f"acc.{t}.3-hop.orig.{n}", acc(t, "orig", "distractors", n).mean())
        for s, v in zip(SEEDS, acc(t, "orig", "distractors", n)):
            compare(f"seedacc.{t}.3-hop.orig.{n}.s{s}", v)
    for n in (5, 10, 20):
        for name, v in (("age", age(t, "orig", n)), ("content", content(t, "orig", n)), ("total", age(t, "orig", n) + content(t, "orig", n))):
            compare(f"{name}.{t}.3-hop.orig.{n}", v.mean()), compare(f"{name}.{t}.3-hop.orig.{n}.min", v.min()), compare(f"{name}.{t}.3-hop.orig.{n}.max", v.max())
        compare(f"share.{t}.{n}", 100 * (age(t, "no", n) - age(t, "orig", n)).mean() / (age(t, "no", n) - age(t, "ext", n)).mean(), 0)
quantities = {**{f"O1.{t}": age(t, "orig") for t in TASKS}, **{f"O2.{t}": age(t, "no") - age(t, "orig") for t in TASKS}, **{f"O3.{t}": age(t, "orig") - content(t, "orig") for t in TASKS}}
p = {k: stats.ttest_1samp(v, 0).pvalue for k, v in quantities.items() if not k.startswith("O1")}
largest = 0
for rank, key in enumerate(sorted(p, key=p.get)):
    largest = max(largest, (6 - rank) * p[key])
    compare(f"{key}.holm", largest, 3)
for key, v in quantities.items():
    low, high = interval(v)
    compare(f"{key}.mean", v.mean()), compare(f"{key}.seed_low", low), compare(f"{key}.seed_high", high), compare(f"{key}.seed_low2", low, 2)
    for s, value in zip(SEEDS, v):
        compare(f"{key}.s{s}", value)
larger = sum((age(t, "orig", n) > content(t, "orig", n)).sum() for t in TASKS for n in (5, 10, 20))
compare("orig.larger", larger, 0)

# ---- 20 new draws: arrays seed x draw
draws = [dict(np.load(NEW / f"draw{d}.npz")) for d in range(101, 121)]


def grid(task, model, training, condition, level):
    return 100 * np.array([[(f[f"{task}_{model}_{LONG[training]}_seed{s}|{condition}|{level}"] == f[f"{task}|answers"]).mean() for f in draws] for s in SEEDS])


def d_age(t, m, r="no", n=20):
    return grid(t, m, r, "distractors", 0) - grid(t, m, r, "age_shift", n)


def d_content(t, m, r="no", n=20):
    return grid(t, m, r, "age_shift", n) - grid(t, m, r, "distractors", n)


total = lambda t, m: d_age(t, m) + d_content(t, m)  # noqa: E731
new = {"P": d_content("QA2", "3-hop"), "H2a": total("QA2", "3-hop"), "H2b": total("QA3", "3-hop"), "H3": d_age("QA1", "3-hop") - d_age("QA2", "3-hop"),
       **{f"H4{c}": grid(t, "3-hop", "ext", "distractors", 20) - grid(t, "3-hop", "no", "distractors", 20) for c, t in zip("abc", TASKS)},
       "H5": total("QA2", "2-hop") - total("QA2", "3-hop")}
margins = {f"{t}.{m}.{n}": d_age(t, m, n=n) - d_content(t, m, n=n) for t, m in (("QA1", "1-hop"), ("QA1", "3-hop"), ("QA2", "2-hop"), ("QA2", "3-hop"), ("QA3", "3-hop")) for n in (5, 10, 20)}
for name, m in {**new, **margins}.items():
    seeds, per_draw = m.mean(axis=1), m.mean(axis=0)
    low, high = interval(seeds)
    rest = ((m - seeds[:, None] - per_draw + m.mean()) ** 2).sum() / 76
    for key, value in (("mean", m.mean()), ("seed_low", low), ("seed_high", high), ("min", per_draw.min()), ("max", per_draw.max()),
                       ("sd_seed", max(0, seeds.var(ddof=1) - rest / 20) ** 0.5), ("sd_draw", max(0, per_draw.var(ddof=1) - rest / 5) ** 0.5)):
        compare(f"D.{name}.{key}", value)
assert all((m > 0).all() for m in margins.values())
compare("D.margin.min", min(m.mean() for m in margins.values())), compare("D.margin.max", max(m.mean() for m in margins.values()))
compare("D.H5.seed45_negative", (new["H5"][3] < 0).sum(), 0)
low_draws = new["P"].mean(axis=0)[new["P"].mean(axis=0) < 5]
compare("D.P.same", 20 - len(low_draws), 0), compare("D.P.failed.min", low_draws.min()), compare("D.P.failed.max", low_draws.max())
assert new["H4a"].mean(axis=0).max() < float(printed["H4a.mean"])  # original draw above every new one

# ---- random questions
questions = [dict(np.load(NEW / f"questions{q}.npz")) for q in range(201, 206)]
chance, wrong_recent = [], []
for t in TASKS:
    groups = [(f[f"{t}|new"] >= 0) & (f[f"{t}|new"] != f[f"{t}|old"]) for f in questions]
    print(t, "main group:", min(g.sum() for g in groups), "to", max(g.sum() for g in groups))
    for name in sorted({k.split("_seed")[0] for k in questions[0] if k.startswith(t) and k.endswith("|random")}):
        _, model, training = name.split("_", 2)
        key = f"Q.{t}.{model}.{ {v: k for k, v in LONG.items()}[training] }"
        for column, (which, target) in {"new": ("random", "new"), "old": ("random", "old"), "acc": ("original", "old"), "chance": ("original", "new")}.items():
            v = 100 * np.array([np.mean([(f[f"{name}_seed{s}|{which}"] == f[f"{t}|{target}"])[g].mean() for f, g in zip(questions, groups)]) for s in SEEDS])
            if column == "chance" and (model in ("2-hop", "3-hop") or (t, model) == ("QA1", "1-hop")):  # models that learned their task
                chance.append(v.mean())
            compare(f"{key}.{column}", v.mean()), compare(f"{key}.{column}.min", v.min()), compare(f"{key}.{column}.max", v.max())

compare("Q.chance.max", max(chance))

# ---- unplanned: age-only control by age of the anchor, read directly from the stories
for t in TASKS:
    ages = []
    for e in json.loads((ROOT / f"data/distractors/{t}_test_seed42.json").read_text(encoding="utf-8"))["levels"]["20"]:
        support = [e["context_ids"].index(i) for i in e["supporting_ids"]]
        verbs = [re.search(r" (got|grabbed|picked up|took|dropped|discarded|left|put down) ", e["context"][i]) for i in support]
        anchor = next((i for i, v in zip(support, verbs) if v), support[0])
        ages.append(len(e["context"]) - 1 - anchor)
    ages = np.array(ages)
    for training in LONG:
        for name, group in (("0-4", ages <= 4), ("5-7", (ages >= 5) & (ages <= 7)), ("8+", ages >= 8)):
            v = 100 * np.array([raw[t, training, s]["age_shift_20"][group].mean() for s in SEEDS])
            compare(f"U.{t}.{training}.{name}", v.mean())

# ---- unplanned: new questions by age of the anchor. Only the choice of the question comes from the frozen program
# (PyTorch and the bAbI archive are needed for this part only)
import sys  # noqa: E402

BABI = (ROOT / "data/raw/babi_tasks_1-20_v1-2.tar.gz").exists()
if BABI:
    sys.path.insert(0, str(ROOT / "experiments/lab12_followup"))
    from followup import random_questions  # noqa: E402

for t in ("QA1", "QA2") if BABI else ():
    ages = []
    for q, f in zip(range(201, 206), questions):
        row = []
        for e, new_answer, old_answer in zip(random_questions(t, q), f[f"{t}|new"], f[f"{t}|old"]):
            name = e["question"].rstrip("? ").split()[-1]
            if t == "QA1":  # last sentence with this person; in QA1 every sentence is a movement
                hits = [i for i, x in enumerate(reversed(e["context"][-50:])) if x.split()[0] == name]
            else:  # last sentence with this object: only taking and dropping name an object
                hits = [i for i, x in enumerate(reversed(e["context"][-50:])) if re.search(rf"\b{name}\b", x)]
            row.append(hits[0] if new_answer >= 0 and new_answer != old_answer else -1)
        ages.append(np.array(row))
    for training in LONG:
        for label, (low, high) in {"0-4": (0, 4), "5-7": (5, 7), "8+": (8, 99)}.items():
            v = 100 * np.array([np.concatenate([(f[f"{t}_3-hop_{LONG[training]}_seed{s}|random"] == f[f"{t}|new"])[(a >= low) & (a <= high)] for f, a in zip(questions, ages)]).mean() for s in SEEDS])
            if (t, label) == ("QA2", "0-4"):
                wrong_recent.append(100 - v.mean())
            compare(f"UQ.{t}.{training}.{label}", v.mean()), compare(f"UQ.{t}.{training}.{label}.min", v.min()), compare(f"UQ.{t}.{training}.{label}.max", v.max())

if BABI:
    compare("UQ.QA2.wrong.min", min(wrong_recent), 0), compare("UQ.QA2.wrong.max", max(wrong_recent), 0)

follow = {k for k in used if k.startswith(("O1", "O2", "O3", "D.", "Q.", "U.", "UQ.", "share", "ages")) or ".orig" in k}
print(f"{len(checked)} numbers recomputed, {len(checked & used)} of them used in the text; wrong: {wrong or 'none'}")
if not BABI:
    print("not checked: UQ.* (new questions by age of the anchor), because the bAbI archive is not in data/raw")
print("follow-up numbers used in the text, not covered here:", sorted(follow - checked))
