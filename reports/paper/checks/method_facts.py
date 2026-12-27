"""Facts about the method that are stated in the paper, computed with the code of the experiments.

python reports/paper/checks/method_facts.py      (about 5 minutes, needs PyTorch and the bAbI archive)

Trains nothing and runs no model on questions. Writes method_facts.csv next to this file:
- coverage of single ages, and of whole age patterns, by extended-RN training (same random generators as the runs);
- share of the original sentences that get an age never seen in no-RN training;
- truncated QA3 training questions for which the rule-based reader fails, and why;
- number of parameters of each model.
"""
import sys
from pathlib import Path

import numpy as np

np.linalg.inv(np.eye(2))  # NumPy before PyTorch, see experiments/lab09/analyze.py
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
import torch  # noqa: E402
from memn2n.data import build_vocab, load_train_val  # noqa: E402
from memn2n.distractors import MEMORY_LIMIT, add_distractors, keep_memory, question_target, shifted_ages  # noqa: E402
from memn2n.experiment import load_grid, make_model, model_config  # noqa: E402
from memn2n.protocol import load_test_examples  # noqa: E402
from memn2n.train import random_empty_ages  # noqa: E402
from memn2n.world import parse_sentence, solve  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

rows = []


def add(fact, task, value, seed=""):
    rows.append({"fact": fact, "task": task, "seed": seed, "value": value})
    print(fact, task, seed, value, flush=True)


for task in ("QA1", "QA2", "QA3"):
    train, _ = load_train_val(task)
    length = torch.tensor([min(MEMORY_LIMIT, len(e["context"])) for e in train])
    longest = int(length.max())
    vocabulary = len(build_vocab(train))
    for label in ("BoW", "1-hop", "2-hop", "3-hop"):
        model = make_model({"seed": 1, "model": label}, vocabulary, model_config(label, load_grid()))
        add(f"parameters {label}", task, sum(p.numel() for p in model.parameters()))
        d = 32
        assert rows[-1]["value"] == (3 * vocabulary * d if label == "BoW" else 4 * vocabulary * d + 2 * 70 * d + d * d)
        assert not [name for name, _ in model.named_parameters() if "bias" in name]

    versions = [v for v in map(add_distractors, load_test_examples(task)) if v]
    patterns = {n: [tuple(shifted_ages(v, n)[:min(MEMORY_LIMIT, len(v[0]["context"]))].tolist()) for v in versions] for n in (5, 10, 20)}
    for n, items in patterns.items():
        add(f"new age for no-RN, share of original sentences, N={n}", task, np.mean([a >= longest for p in items for a in p]))

    stories = (torch.arange(longest)[None] < length[:, None]).long()[:, :, None]  # only the lengths matter
    for seed in (42, 43, 44, 45, 46):
        shuffle, ages = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1000)
        loader = DataLoader(TensorDataset(torch.arange(len(train))), batch_size=32, shuffle=True, generator=shuffle)
        count, seen = torch.zeros(70, dtype=torch.long), set()
        for _ in range(60):
            for (index,) in loader:
                part = random_empty_ages(stories[index], 20, ages)
                count += torch.bincount(part[stories[index][:, :, 0].bool()], minlength=70)
                seen.update(tuple(row[:n]) for row, n in zip(part.tolist(), length[index].tolist()))
        top = int(count.nonzero().max())
        assert (count[:top + 1] > 0).all() and top >= max(max(p) for p in patterns[20])
        add("extended-RN, oldest age in training", task, top, seed)
        add("extended-RN, times the oldest age was presented", task, int(count[top]), seed)
        add("extended-RN, times the most frequent age was presented", task, int(count.max()), seed)
        for n, items in patterns.items():
            add(f"extended-RN, share of test age patterns also in training, N={n}", task, np.mean([p in seen for p in items]), seed)

    if task != "QA3":
        continue
    failures = causes = 0
    cut = [e for e in train if len(e["context"]) > MEMORY_LIMIT]
    for e in cut:
        kept = keep_memory(e, 0)["context"]
        if solve(kept, e["question"]) == e["answer"]:
            continue
        failures += 1
        assert solve(kept, e["question"]) is None and solve(e["context"], e["question"]) == e["answer"]
        lost = e["context"][:-MEMORY_LIMIT]
        events = [s for s in lost if parse_sentence(s)["action"] != "move" and parse_sentence(s)["thing"] == question_target(e["question"])]
        causes += parse_sentence(events[-1])["action"] == "take" and solve([events[-1], *kept], e["question"]) == e["answer"]
    add("truncated training questions", task, len(cut))
    add("reader gives no answer after truncation", task, failures)
    add("fixed by restoring only the cut sentence where the object was taken", task, causes)

pd.DataFrame(rows).to_csv(HERE / "method_facts.csv", index=False)
