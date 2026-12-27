"""Small tables for the figures that need the stories or a checkpoint. Trains nothing, changes no result.

python reports/paper/figures/fig_data.py

It counts ages and sentences in the stories, and reads one Lab 09 checkpoint for the two attention examples.
The output, in data/, is in Git: make_figures.py needs neither the dataset nor the checkpoints.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

np.linalg.inv(np.eye(2))  # NumPy must start before PyTorch, see experiments/lab09/analyze.py

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "experiments/lab10")]

from explore import is_correct, load_final_model, prepare, supporting_slots, trace  # noqa: E402

from memn2n.data import load_train_val  # noqa: E402
from memn2n.distractors import keep_memory, support_depth  # noqa: E402
from memn2n.train import random_empty_ages  # noqa: E402

OUT = HERE / "data"
TASKS, LEVELS = ["QA1", "QA2", "QA3"], ["0", "5", "10", "20"]


def saved_stories(task, split):
    return json.loads((ROOT / f"data/distractors/{task}_{split}_seed42.json").read_text(encoding="utf-8"))["levels"]


def anchor_age(example):
    return len(example["context"]) - 1 - supporting_slots(example)[0]


def anchor_ages():
    """Questions by age of the anchor: training (both conditions) and N = 20."""
    rows = []
    for task in TASKS:
        train = [keep_memory(e, 0) for e in load_train_val(task)[0]]
        sources = {"training, no-RN": [anchor_age(e) for e in train]}
        # extended-RN: the function used in training, one draw for each question, generator seed 0
        slots = torch.zeros(len(train), 50, 1, dtype=torch.long)
        for i, e in enumerate(train):
            slots[i, :len(e["context"])] = 1
        ages = random_empty_ages(slots, 20, torch.Generator().manual_seed(0))
        sources["training, extended-RN"] = [int(ages[i, supporting_slots(e)[0]]) for i, e in enumerate(train)]
        for split in ("validation", "test"):
            for level in ("0", "20"):
                sources[f"{split}, N={level}"] = [anchor_age(keep_memory(e, int(level))) for e in saved_stories(task, split)[level]]
        for source, values in sources.items():
            counts = pd.Series(values).value_counts().sort_index()
            rows += [{"task": task, "source": source, "age": age, "questions": n} for age, n in counts.items()]
    return pd.DataFrame(rows)


def story_statistics():
    """Story length (training), depth of the oldest supporting fact and distractor positions (validation)."""
    rows = []
    for task in TASKS:
        lengths = pd.Series([len(e["context"]) for e in load_train_val(task)[0]]).value_counts().sort_index()
        rows += [{"task": task, "measure": "sentences, training", "value": v, "count": n} for v, n in lengths.items()]
        levels = saved_stories(task, "validation")
        for level in LEVELS:
            depth = pd.Series([support_depth(e) for e in levels[level]]).value_counts().sort_index()
            rows += [{"task": task, "measure": f"depth, N={level}", "value": v, "count": n} for v, n in depth.items()]
        places = []
        for e in levels["20"]:
            ids = keep_memory(e, 20)["context_ids"]
            places += [i / (len(ids) - 1) for i, name in enumerate(ids) if name.startswith("d")]
        for i, n in enumerate(np.histogram(places, bins=10, range=(0, 1))[0]):
            rows.append({"task": task, "measure": "distractor position, N=20", "value": (i + 0.5) / 10, "count": n})
    return pd.DataFrame(rows)


def control_example():
    """First QA2 validation question with 3 to 5 sentences whose anchor leaves ages 0-4 at N = 5."""
    levels = saved_stories("QA2", "validation")
    for clean, longer in zip(levels["0"], levels["5"]):
        if 3 <= len(clean["context"]) <= 5 and anchor_age(clean) <= 4 < anchor_age(longer):
            anchor, others = supporting_slots(longer)
            return {"story": clean["source_story"], "question": clean["question"], "answer": clean["answer"],
                    "sentences": longer["context"], "ids": longer["context_ids"], "clean_ids": clean["context_ids"],
                    "anchor": anchor, "others": others}


def attention_examples():
    """Rules of Lab 10. QA2 validation, 3-hop no-RN, seed 42, 6 to 10 sentences, right with normal ages."""
    data, model = prepare("QA2"), load_final_model("QA2", "3-hop", "standard", 42)
    sizes = torch.tensor([len(m["context"]) for m in data["memories"]])
    short = (sizes >= 6) & (sizes <= 10) & is_correct(model, data, data["ages"][0])
    shifted = is_correct(model, data, data["ages"][20])
    old = data["ages"][20][torch.arange(len(sizes)), data["anchor"]] > 4
    result = {}
    for name, chosen in (("failure", short & ~shifted), ("success", short & shifted & old)):
        found = chosen.nonzero().flatten()
        i = found[0].item()
        memory = data["memories"][i]
        anchor, others = supporting_slots(memory)
        n = len(memory["context"])
        result[name] = {"index": i, "candidates": len(found), "sentences": memory["context"], "question": memory["question"],
                        "answer": data["words"][data["answers"][i].item()], "anchor": anchor, "others": others}
        for level in (0, 20):
            ages = data["ages"][level][i:i + 1]
            logits, weights, _ = trace(model, data["stories"][i:i + 1], data["questions"][i:i + 1], ages)
            result[name][str(level)] = {"ages": ages[0, :n].tolist(), "weights": weights[0, :, :n].T.double().numpy().round(6).tolist(),
                                        "prediction": data["words"][logits.argmax(dim=-1).item()]}
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    anchor_ages().to_csv(OUT / "anchor_ages.csv", index=False)
    story_statistics().to_csv(OUT / "story_statistics.csv", index=False)
    for name, content in (("control_example", control_example()), ("attention_examples", attention_examples())):
        (OUT / f"{name}.json").write_text(json.dumps(content, indent=1), encoding="utf-8")
