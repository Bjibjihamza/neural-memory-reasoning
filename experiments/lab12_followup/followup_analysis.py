"""Analysis of the follow-up experiments. Written before them; rules: docs/FOLLOWUP_PROTOCOL.md.

python experiments/lab12_followup/followup_analysis.py check   known data only: must give the values of Lab 09
python experiments/lab12_followup/followup_analysis.py         the follow-up results
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

np.linalg.inv(np.eye(2))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "experiments/lab09")]
import analyze as lab09  # noqa: E402
from analyze import HYPOTHESES, T_LIMIT, age, cell, holm, t_two_sided_p  # noqa: E402

TASKS, SEEDS = ["QA1", "QA2", "QA3"], [42, 43, 44, 45, 46]
DRAW_SEEDS, QUESTION_SEEDS = range(101, 121), range(201, 206)
LEARNED = [("QA1", "1-hop"), ("QA1", "3-hop"), ("QA2", "2-hop"), ("QA2", "3-hop"), ("QA3", "3-hop")]
PREDICTIONS = ROOT / "outputs/predictions/lab12_followup"
STABLE_DRAWS = 16  # of 20


def age_minus_content(task, model, training="standard", level=20):
    return [cell(1, task, model, "distractors", 0, training), cell(-2, task, model, "age_shift", level, training),
            cell(1, task, model, "distractors", level, training)]


def contrast(kind, sign, task, training, model="3-hop", level=20):
    first, second = {"age": (("distractors", 0), ("age_shift", level)), "content": (("age_shift", level), ("distractors", level)),
                     "total": (("distractors", 0), ("distractors", level))}[kind]
    return [cell(sign, task, model, *first, training), cell(-sign, task, model, *second, training)]


def load_stories():
    stories = {}
    for task in TASKS:
        content = json.loads((ROOT / f"data/distractors/{task}_test_seed42.json").read_text(encoding="utf-8"))
        stories[task] = np.array([e["source_story"] for e in content["levels"]["0"]])
    return stories


class Correct:
    """0/1 arrays, one value per question, for (task, model, training, condition, level) and a training seed."""

    def __init__(self, folders):
        self.folders, self.cache = folders, {}

    def __call__(self, key, seed):
        task, model, training, condition, level = key
        if (key, seed) not in self.cache:
            with np.load(self.folders[training] / f"{task}_{model}_{training}_seed{seed}.npz") as arrays:
                self.cache[key, seed] = arrays[f"{condition}_{level}_prediction"] == arrays["answers"]
        return self.cache[key, seed]


class DrawCorrect:
    """The same for one of the new draws. ``draw=None``: share of the draws in which the answer is correct."""

    def __init__(self, files, draw=None):
        self.files, self.draw = files, draw

    def one(self, arrays, key, seed):
        task, model, training, condition, level = key
        return arrays[f"{task}_{model}_{training}_seed{seed}|{condition}|{level}"] == arrays[f"{task}|answers"]

    def __call__(self, key, seed):
        if self.draw is not None:
            return self.one(self.files[self.draw], key, seed)
        return np.mean([self.one(arrays, key, seed) for arrays in self.files], axis=0)


def seed_values(terms, correct):
    return np.array([sum(term[0] * correct(term[1:], s).mean() for term in terms) for s in SEEDS])


def describe(terms, correct, stories):
    """Mean, five values, seed interval, story interval and t-test, as in Lab 09."""
    values = seed_values(terms, correct)
    error = values.std(ddof=1) / 5**0.5
    low, high = lab09.story_interval(terms, SEEDS, correct, stories)
    return {"mean": values.mean(), "seed_low": values.mean() - T_LIMIT * error, "seed_high": values.mean() + T_LIMIT * error,
            "story_low": low, "story_high": high, "p": t_two_sided_p(values.mean() / error) if error > 0 else float(values.mean() == 0),
            "same_direction": bool((values > 0).all()), "values": " ".join(f"{v:+.4f}" for v in values)}


def crossed_interval(terms, files, stories, draws=10_000):
    """Bootstrap that draws training seeds, distractor draws and stories together."""
    generator = np.random.default_rng(0)
    parts = []
    for task in dict.fromkeys(term[1] for term in terms):
        names, index = np.unique(stories[task], return_inverse=True)
        sums = np.array([[np.bincount(index, weights=sum(term[0] * DrawCorrect(files, d)(term[1:], s).astype(float)
                                                          for term in terms if term[1] == task), minlength=len(names))
                          for d in range(len(files))] for s in SEEDS])
        parts.append((sums, np.bincount(index)))
    result = np.zeros(draws)
    for start in range(0, draws, 500):
        seeds = generator.multinomial(5, [1 / 5] * 5, 500) / 5
        chosen = generator.multinomial(len(files), [1 / len(files)] * len(files), 500) / len(files)
        for sums, sizes in parts:
            weights = generator.multinomial(len(sizes), [1 / len(sizes)] * len(sizes), 500)
            average = np.einsum("bs,bd,sdt->bt", seeds, chosen, sums, optimize=True)
            result[start:start + 500] += (average * weights).sum(axis=1) / (weights * sizes).sum(axis=1)
    return np.percentile(result, [2.5, 97.5])


def components(matrix):
    """Standard deviations of seed, draw and the rest, two-way table without repetition (negative variances become 0)."""
    s, d = matrix.shape
    mean, rows, columns = matrix.mean(), matrix.mean(axis=1), matrix.mean(axis=0)
    ms_seed, ms_draw = d * rows.var(ddof=1), s * columns.var(ddof=1)
    ms_rest = ((matrix - rows[:, None] - columns + mean) ** 2).sum() / ((s - 1) * (d - 1))
    return {"sd_seed": max(0, (ms_seed - ms_rest) / d) ** 0.5, "sd_draw": max(0, (ms_draw - ms_rest) / s) ** 0.5, "sd_rest": ms_rest**0.5}


def results_with(base, correct):
    """The results table of Lab 09, with the accuracies of another draw."""
    table = base.copy()
    table["accuracy"] = [correct((r.task, r.model, r.training, r.condition, r.level), r.seed).mean() for r in table.itertuples()]
    return table


def analyze_draws(files, stories, base):
    # The unit of replication is the training seed. The draws reuse the same five models, so they are averaged
    # inside each seed first: every interval and test below has five values, never 100.
    average = DrawCorrect(files)
    old = pd.read_csv(ROOT / "experiments/lab09/hypotheses.csv").set_index("hypothesis")
    new = lab09.test_hypotheses(results_with(base, average), average, stories, SEEDS).set_index("hypothesis")
    each = [lab09.test_hypotheses(results_with(base, DrawCorrect(files, d)), DrawCorrect(files, d), stories, SEEDS).set_index("hypothesis")
            for d in range(len(files))]
    rows, per_draw = [], []
    for name, (text, minimum, terms) in HYPOTHESES.items():
        if name.startswith("H1"):
            continue  # clean stories only: no distractors
        matrix = np.array([seed_values(terms, DrawCorrect(files, d)) for d in range(len(files))]).T
        verdicts = [t.loc[name, "verdict"] for t in each]
        same = sum(v == old.loc[name, "verdict"] for v in verdicts)
        label = new.loc[name, "verdict"]
        low, high = crossed_interval(terms, files, stories)
        rows.append({"quantity": name, "text": text, "minimum": minimum, "lab09_mean": old.loc[name, "mean"], "lab09_verdict": old.loc[name, "verdict"],
                     **new.loc[name, ["mean", "seed_low", "seed_high", "story_low", "story_high", "same_direction", "p_holm", "values"]],
                     "averaged_label": label, "draws_with_lab09_label": same,
                     "stability": "not stable" if label != old.loc[name, "verdict"] else "stable" if same >= STABLE_DRAWS else "partly stable",
                     "crossed_low": low, "crossed_high": high, "draw_mean_min": matrix.mean(axis=0).min(), "draw_mean_max": matrix.mean(axis=0).max(),
                     "draws_above_minimum": int((matrix.mean(axis=0) >= minimum).sum()), "draws_below_draw42": int((matrix.mean(axis=0) < old.loc[name, "mean"]).sum()),
                     **components(matrix)})
        per_draw += [{"quantity": name, "draw": d, "mean": matrix[:, d].mean(), "verdict": verdicts[d],
                      "values": " ".join(f"{v:+.4f}" for v in matrix[:, d])} for d in range(len(files))]
    for level in (5, 10, 20):
        for task, model in LEARNED:
            terms = age_minus_content(task, model, level=level)
            matrix = np.array([seed_values(terms, DrawCorrect(files, d)) for d in range(len(files))]).T
            info = describe(terms, average, stories)
            holds = info["same_direction"] and info["seed_low"] > 0 and info["story_low"] > 0
            low, high = crossed_interval(terms, files, stories)
            rows.append({"quantity": f"age-content {task} {model} N={level}", **info, "crossed_low": low, "crossed_high": high,
                         "stability": "stable" if holds and (matrix > 0).all(axis=0).sum() >= STABLE_DRAWS else "partly stable" if holds else "not stable",
                         "draws_with_lab09_label": int((matrix > 0).all(axis=0).sum()), "draw_mean_min": matrix.mean(axis=0).min(),
                         "draw_mean_max": matrix.mean(axis=0).max(), **components(matrix)})
    return pd.DataFrame(rows), pd.DataFrame(per_draw)


def analyze_noise(correct, stories):
    """12.8C. O1: size of the age contrast. O2: is it smaller than with no-RN? O3: is it larger than the content contrast?"""
    rn, rows = "original_rn", []
    for task in ("QA2", "QA1", "QA3"):
        clean = seed_values([cell(1, task, "3-hop", "distractors", 0, rn)], correct).mean()
        info = describe(contrast("age", 1, task, rn), correct, stories)
        label = ("at least 5" if min(info["seed_low"], info["story_low"]) > 0.05 else
                 "below 5" if max(info["seed_high"], info["story_high"]) < 0.05 else "inconclusive")
        rows.append({"question": "O1", "task": task, "text": "age contrast, original RN", **info, "answer": label, "clean": clean})
        for name, text, terms in (
                ("O2", "age contrast, no-RN - original RN", contrast("age", 1, task, "standard") + contrast("age", -1, task, rn)),
                ("O3", "age contrast - content contrast, original RN", age_minus_content(task, "3-hop", rn))):
            rows.append({"question": name, "task": task, "text": text, **describe(terms, correct, stories), "clean": clean})
    corrected = holm({n: r["p"] for n, r in enumerate(rows) if r["question"] != "O1"})
    for n, r in enumerate(rows):
        if r["question"] != "O1":
            r["p_holm"] = corrected[n]
            strong = min(r["seed_low"], r["story_low"]) > 0 and r["same_direction"] and r["p_holm"] < 0.05
            reverse = max(r["seed_high"], r["story_high"]) < 0 and r["p_holm"] < 0.05
            r["answer"] = "yes" if strong else "opposite" if reverse else "inconclusive"
        if r["clean"] < 0.8:
            r["answer"] = "not interpretable"
    for task in TASKS:  # described, without an answer
        for level in (5, 10, 20):
            for kind in ("total", "age", "content"):
                rows.append({"question": "described", "task": task, "text": f"{kind} contrast, original RN, N={level}",
                             **describe(contrast(kind, 1, task, rn, level=level), correct, stories)})
        for level in (0, 20):
            for other in ("standard", "random_age"):
                rows.append({"question": "described", "task": task, "text": f"accuracy, original RN - {other}, N={level}",
                             **describe([cell(1, task, "3-hop", "distractors", level, rn), cell(-1, task, "3-hop", "distractors", level, other)],
                                        correct, stories)})
    return pd.DataFrame(rows)


def analyze_questions(files):
    """Shares per model, averaged over the five assignments, then mean and range over the training seeds."""
    rows = []
    for name in sorted(k.split("|")[0] for k in files[0] if k.endswith("|random")):
        task, model, training, seed = name.rsplit("_seed", 1)[0].split("_", 2) + [int(name.rsplit("seed", 1)[1])]
        shares = []
        for f in files:
            old, new, given, before = f[f"{task}|old"], f[f"{task}|new"], f[f"{name}|random"], f[f"{name}|original"]
            group = (new >= 0) & (new != old)  # only here can we tell the two answers apart
            same, none = new == old, new < 0
            shares.append({"questions_in_group": group.sum(), "questions_same_answer": same.sum(), "questions_no_answer": none.sum(),
                           "follows_new": (given == new)[group].mean(), "keeps_old": (given == old)[group].mean(),
                           "other": ((given != new) & (given != old))[group].mean(), "clean_accuracy_in_group": (before == old)[group].mean(),
                           "new_answer_by_coincidence": (before == new)[group].mean(), "answer_unchanged": (given == before)[group].mean(),
                           "correct_when_same_answer": (given == old)[same].mean(), "old_answer_when_no_answer": (given == old)[none].mean(),
                           "old_answer_all_questions": (given == old).mean()})
        rows.append({"task": task, "model": model, "training": training, "seed": seed, **pd.DataFrame(shares).mean()})
    table = pd.DataFrame(rows)
    groups = table.groupby(["task", "model", "training"])
    summary = groups[[c for c in table if c not in ("task", "model", "training", "seed")]].mean()
    summary["reading"] = groups.apply(lambda g: "mostly follows the question" if (g["follows_new"] > 0.5).all() else
                                      "mostly ignores the question" if (g["keeps_old"] > 0.5).all() else "mixed", include_groups=False)
    return table, summary.reset_index()


def check(stories, base):
    """Draw 42 used three times, and no-RN used as original RN: every value is known in advance."""
    correct = Correct({"standard": LAB09, "random_age": LAB09})
    arrays = {}
    for r in base.itertuples():
        arrays[f"{r.task}_{r.model}_{r.training}_seed{r.seed}|{r.condition}|{r.level}"] = correct((r.task, r.model, r.training, r.condition, r.level), r.seed)
    arrays.update({f"{task}|answers": True for task in TASKS})
    old = pd.read_csv(ROOT / "experiments/lab09/hypotheses.csv").set_index("hypothesis")
    table, _ = analyze_draws([arrays] * 3, stories, base)
    table = table.set_index("quantity")
    for name in old.index.drop(["H1a", "H1b"]):
        for column in ("mean", "seed_low", "seed_high", "story_low", "story_high"):
            assert abs(table.loc[name, column] - old.loc[name, column]) < 1e-9, (name, column)
        assert table.loc[name, "averaged_label"] == old.loc[name, "verdict"] and table.loc[name, "sd_draw"] < 1e-9
    print("draws: with draw 42 repeated, all means, intervals and verdicts of Lab 09 are found again")

    class Stand(Correct):
        def __call__(self, key, seed):
            return super().__call__((*key[:2], "standard" if key[2] == "original_rn" else key[2], *key[3:]), seed)

    noise = analyze_noise(Stand({"standard": LAB09, "random_age": LAB09}), stories)
    assert (noise[noise["question"] == "O2"]["mean"].abs() < 1e-12).all()
    content = noise[(noise["task"] == "QA2") & (noise["text"] == "content contrast, original RN, N=20")].iloc[0]
    assert abs(content["mean"] - old.loc["P", "mean"]) < 1e-9 and abs(content["seed_low"] - old.loc["P", "seed_low"]) < 1e-9
    print("noise: with no-RN in place of original RN, the values of Lab 09 are found again and O2 is 0")
    new, original = np.array([1, 2, 3, -1]), np.array([5, 5, 5, 5])
    fake = {f"QA1_3-hop_standard_seed{s}|{k}": v for s in SEEDS for k, v in (("random", np.array([1, 2, 5, 5])), ("original", original))}
    fake["QA1_3-hop_standard_seed42|original"] = np.array([1, 5, 5, 5])  # one coincidence in one seed
    row = analyze_questions([{**fake, "QA1|old": original, "QA1|new": new}])[1].iloc[0]
    assert row["questions_in_group"] == 3 and abs(row["follows_new"] - 2 / 3) < 1e-12 and row["old_answer_all_questions"] == 0.5
    assert abs(row["new_answer_by_coincidence"] - 1 / 15) < 1e-12 and row["questions_no_answer"] == 1
    print("questions: a small example gives the expected shares")


LAB09 = ROOT / "outputs/predictions/lab09_final/test"


def main():
    stories = load_stories()
    base = pd.read_csv(ROOT / "experiments/lab09/results_test.csv")
    if "check" in sys.argv:
        return check(stories, base)
    files = [dict(np.load(PREDICTIONS / f"draw{s}.npz")) for s in DRAW_SEEDS]
    table, per_draw = analyze_draws(files, stories, base)
    table.to_csv(HERE / "draws.csv", index=False)
    per_draw.assign(draw=[DRAW_SEEDS[d] for d in per_draw["draw"]]).to_csv(HERE / "draws_each.csv", index=False)
    correct = Correct({"standard": LAB09, "random_age": LAB09, "original_rn": PREDICTIONS / "original_rn"})
    main_table, averaged = analyze_noise(correct, stories), analyze_noise(DrawCorrect(files), stories)
    pd.concat([main_table.assign(distractors="draw 42"), averaged.assign(distractors="mean of 20 new draws")]).to_csv(HERE / "original_rn.csv", index=False)
    each, summary = analyze_questions([dict(np.load(PREDICTIONS / f"questions{s}.npz")) for s in QUESTION_SEEDS])
    each.to_csv(HERE / "questions_each_seed.csv", index=False)
    summary.to_csv(HERE / "questions.csv", index=False)
    print("saved: draws.csv, draws_each.csv, original_rn.csv, questions_each_seed.csv, questions.csv")


if __name__ == "__main__":
    main()
