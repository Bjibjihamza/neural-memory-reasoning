"""Second computation of the follow-up numbers, from the raw predictions, without the code of followup_analysis.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NEW, OLD = ROOT / "outputs/predictions/lab12_followup", ROOT / "outputs/predictions/lab09_final/test"
SEEDS = range(42, 47)
draws = [dict(np.load(NEW / f"draw{d}.npz")) for d in range(101, 121)]


def accuracy(task, model, training, seed, condition, level, draw=None):
    name = f"{task}_{model}_{training}_seed{seed}"
    if draw is not None:
        return 100 * np.mean(draw[f"{name}|{condition}|{level}"] == draw[f"{task}|answers"])
    with np.load((NEW / "original_rn" if training == "original_rn" else OLD) / f"{name}.npz") as f:
        return 100 * np.mean(f[f"{condition}_{level}_prediction"] == f["answers"])


def contrasts(task, model, training, seed, level, draw=None):
    clean, aged, full = (accuracy(task, model, training, seed, c, n, draw)
                         for c, n in (("distractors", 0), ("age_shift", level), ("distractors", level)))
    return {"age": clean - aged, "content": aged - full, "total": clean - full}


def summary(values):
    values = np.array(values)
    low, high = stats.t.interval(0.95, 4, values.mean(), stats.sem(values))
    return values.mean(), low, high, stats.ttest_1samp(values, 0).pvalue


worst, count = 0, 0


def compare(row, values, scale=100):
    global worst, count
    expected = np.array([row["mean"], row["seed_low"], row["seed_high"]]) * scale
    worst, count = max(worst, np.abs(expected - summary(values)[:3]).max()), count + 1


# 1. original RN, draw 42 and mean of the new draws
table = pd.read_csv(HERE / "original_rn.csv")
for r in table[table["question"] != "described"].to_dict("records"):
    def value(seed, draw):
        rn = contrasts(r["task"], "3-hop", "original_rn", seed, 20, draw)
        return {"O1": lambda: rn["age"], "O3": lambda: rn["age"] - rn["content"],
                "O2": lambda: contrasts(r["task"], "3-hop", "standard", seed, 20, draw)["age"] - rn["age"]}[r["question"]]()
    compare(r, [value(s, None) if r["distractors"] == "draw 42" else np.mean([value(s, d) for d in draws]) for s in SEEDS])

# 2. the draws: P, H5 and the central observation
table = pd.read_csv(HERE / "draws.csv").set_index("quantity")
content = lambda task, s, d: contrasts(task, "3-hop", "standard", s, 20, d)["content"]
matrix = np.array([[content("QA2", s, d) for d in draws] for s in SEEDS])
compare(table.loc["P"], matrix.mean(axis=1))
labels = ["supported" if v.mean() >= 5 and (v > 0).all() and summary(v)[1] > 0 else "other" for v in matrix.T]
print("P, draws with the label supported (story interval not checked here):", labels.count("supported"), "| csv:", table.loc["P", "draws_with_lab09_label"])
for name in table.index[table.index.str.startswith("age-content")]:
    _, task, model, level = name.split()
    m = np.array([[(c := contrasts(task, model, "standard", s, int(level[2:]), d))["age"] - c["content"] for d in draws] for s in SEEDS])
    compare(table.loc[name], m.mean(axis=1))
    assert (m > 0).all(axis=0).sum() == table.loc[name, "draws_with_lab09_label"]

# 3. random questions
table = pd.read_csv(HERE / "questions_each_seed.csv")
files = [dict(np.load(NEW / f"questions{q}.npz")) for q in range(201, 206)]
for r in table.to_dict("records"):
    name, shares = f"{r['task']}_{r['model']}_{r['training']}_seed{r['seed']}", []
    for f in files:
        rows = [(o, n, g) for o, n, g in zip(f[f"{r['task']}|old"], f[f"{r['task']}|new"], f[f"{name}|random"]) if n != -1 and n != o]
        shares.append([np.mean([g == n for o, n, g in rows]), np.mean([g == o for o, n, g in rows])])
    difference = np.abs(np.mean(shares, axis=0) - [r["follows_new"], r["keeps_old"]]).max() * 100
    worst, count = max(worst, difference), count + 1
print(f"{count} results computed twice, largest difference {worst:.1e} points")
assert worst < 1e-9
