"""UNPLANNED analysis, written AFTER the follow-up results. Not part of docs/FOLLOWUP_PROTOCOL.md: post-hoc, no decision rule.

Two questions raised by the results, answered from the saved predictions only (no new model output):
1. original RN: is the loss on the questions whose anchor is older than every anchor age of the training?
2. random questions, QA1 and QA2: do the models fail when the new question needs an old fact?
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "reports/paper/figures")]
from fig_data import anchor_age, saved_stories  # noqa: E402
from followup import QUESTION_SEEDS, SEEDS, TASKS, random_questions  # noqa: E402

from memn2n.distractors import keep_memory  # noqa: E402
from memn2n.world import parse_sentence  # noqa: E402

NEW, OLD = ROOT / "outputs/predictions/lab12_followup", ROOT / "outputs/predictions/lab09_final/test"
TRAININGS = ["standard", "original_rn", "random_age"]
BINS = {"0-4": (0, 4), "5-7": (5, 7), "8+": (8, 99)}


def new_anchor_age(example):
    """Age of the last sentence about the new object (QA2), or of the last move of the new person (QA1)."""
    context = keep_memory(example, 0)["context"]
    words = example["question"].strip(" ?").split()
    facts = [parse_sentence(s) for s in context]
    if words[2] == "the":
        slots = [i for i, f in enumerate(facts) if f["action"] != "move" and f["thing"] == words[3]]
    else:
        slots = [i for i, f in enumerate(facts) if f["action"] == "move" and f["person"] == words[2]]
    return len(context) - 1 - slots[-1]


def groups(ages):
    return {name: (ages >= low) & (ages <= high) for name, (low, high) in BINS.items()}


def main():
    rows = []
    for task in TASKS:
        ages = np.array([anchor_age(keep_memory(e, 20)) for e in saved_stories(task, "test")["20"]])
        for training in TRAININGS:
            for seed in SEEDS:
                folder = NEW / "original_rn" if training == "original_rn" else OLD
                with np.load(folder / f"{task}_3-hop_{training}_seed{seed}.npz") as f:
                    clean, aged = f["distractors_0_prediction"] == f["answers"], f["age_shift_20_prediction"] == f["answers"]
                assert len(ages) == len(clean)
                for name, group in groups(ages).items():
                    rows.append({"analysis": "age-only control, N=20", "task": task, "model": "3-hop", "training": training, "seed": seed, "anchor_age": name,
                                 "questions": group.sum(), "clean_accuracy": clean[group].mean(), "accuracy": aged[group].mean()})
    files = {s: dict(np.load(NEW / f"questions{s}.npz")) for s in QUESTION_SEEDS}
    for task in ("QA1", "QA2"):
        found = {}
        for s in QUESTION_SEEDS:
            old, new = files[s][f"{task}|old"], files[s][f"{task}|new"]
            main_group = (new >= 0) & (new != old)
            ages = np.full(len(old), -1)
            examples = random_questions(task, s)
            ages[main_group] = [new_anchor_age(e) for e, use in zip(examples, main_group) if use]
            found[s] = ages
        for name in (k.split("|")[0] for k in files[201] if k.startswith(task) and k.endswith("|random") and "-hop" in k):
            _, model, rest = name.split("_", 2)
            training, seed = rest.rsplit("_seed", 1)
            if (task, model) == ("QA2", "1-hop"):
                continue  # task not learned
            for b in BINS:
                right = [(files[s][f"{name}|random"] == files[s][f"{task}|new"])[groups(found[s])[b]] for s in QUESTION_SEEDS]
                kept = [(files[s][f"{name}|random"] == files[s][f"{task}|old"])[groups(found[s])[b]] for s in QUESTION_SEEDS]
                if sum(map(len, right)):
                    rows.append({"analysis": "random question, main group", "task": task, "model": model, "training": training, "seed": int(seed), "anchor_age": b,
                                 "questions": np.mean([len(r) for r in right]), "accuracy": np.concatenate(right).mean(), "keeps_old": np.concatenate(kept).mean()})
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "unplanned_by_anchor_age.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.groupby(["analysis", "task", "model", "training", "anchor_age"], sort=False)[["questions", "clean_accuracy", "accuracy", "keeps_old"]]
          .mean().join(table.groupby(["analysis", "task", "model", "training", "anchor_age"], sort=False).accuracy.agg(["min", "max"])).round(3).to_string())


if __name__ == "__main__":
    main()
