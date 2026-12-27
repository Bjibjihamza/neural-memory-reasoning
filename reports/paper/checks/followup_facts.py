"""Ages of the anchor in the 15 original-RN runs. Replays their batches and their noise exactly. Trains nothing.

python reports/paper/checks/followup_facts.py      writes followup_facts.csv
The replay ends in the generator state that the checkpoint saved, so the order of the questions is the same.
docs/FOLLOWUP_PROTOCOL.md has approximate counts, written before the runs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

np.linalg.inv(np.eye(2))  # NumPy must start before PyTorch, see experiments/lab09/analyze.py

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "experiments/lab12_followup"), str(ROOT / "reports/paper/figures")]
from fig_data import anchor_age, saved_stories, supporting_slots  # noqa: E402
from followup import original_noise_ages  # noqa: E402

from memn2n.data import load_train_val  # noqa: E402
from memn2n.distractors import keep_memory  # noqa: E402

from memn2n.experiment import load_task  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

rows = []
for task in ("QA1", "QA2", "QA3"):
    examples = [keep_memory(e, 0) for e in load_train_val(task)[0]]
    stories = load_task(task)["train"].tensors[0]
    assert ((stories != 0).any(dim=2).sum(dim=1) == torch.tensor([len(e["context"]) for e in examples])).all()
    anchors, size = torch.tensor([supporting_slots(e)[0] for e in examples]), stories.shape[1]
    test = np.array([anchor_age(keep_memory(e, 20)) for e in saved_stories(task, "test")["20"]])
    for seed in range(42, 47):
        shuffle, noise = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 2000)
        loader = DataLoader(TensorDataset(stories, anchors), batch_size=32, shuffle=True, generator=shuffle)
        counts = np.zeros(50, int)
        for _ in range(60):
            for batch, anchor in loader:
                ages = original_noise_ages(batch, size, noise)[torch.arange(len(batch)), anchor]
                counts += np.bincount(ages.numpy(), minlength=50)
        saved = torch.load(ROOT / f"outputs/checkpoints/lab12_original_rn/{task}_3-hop_original_rn_seed{seed}.pt")
        assert torch.equal(saved["shuffle_state"], shuffle.get_state())
        oldest = int(np.flatnonzero(counts).max())
        rows.append({"task": task, "seed": seed, "memory size": size, "presentations": counts.sum(), "anchor older than 4": counts[5:].sum(), **{f"anchor at age {a}": counts[a] for a in range(5, 10)},
                     "oldest anchor age": oldest, "test questions with an older anchor, N=20": (test > oldest).mean()})
table = pd.DataFrame(rows)
table.to_csv(HERE / "followup_facts.csv", index=False)
print(table.to_string())
