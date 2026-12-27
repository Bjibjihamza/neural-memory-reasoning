"""Simple reference for the accuracy tables: answer with the last location mentioned in the story.

python reports/paper/checks/reference_facts.py      writes reference_facts.csv next to this file

Test questions, eligible only. Uses no model. For the 1-hop models, the saved predictions of Lab 09 also give
the share of answers that equal this location. Descriptive, chosen after the results.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from memn2n.distractors import add_distractors  # noqa: E402
from memn2n.experiment import load_task  # noqa: E402
from memn2n.protocol import load_test_examples  # noqa: E402
from memn2n.world import parse_sentence  # noqa: E402

rows = []
for task in ("QA1", "QA2", "QA3"):
    word2id = load_task(task)["word2id"]
    versions = [v for v in map(add_distractors, load_test_examples(task)) if v is not None]
    for level in (0, 20):
        last = np.array([word2id[[f["thing"] for f in map(parse_sentence, v[level]["context"]) if f["action"] == "move"][-1]]
                         for v in versions])
        shares = []
        for seed in range(42, 47):
            with np.load(ROOT / f"outputs/predictions/lab09_final/test/{task}_1-hop_standard_seed{seed}.npz") as saved:
                shares.append((saved[f"distractors_{level}_prediction"] == last).mean())
                answers = saved["answers"]
        rows.append({"task": task, "level": level, "questions": len(last), "last location is correct": (last == answers).mean(),
                     "1-hop no-RN answers with it": np.mean(shares)})
pd.DataFrame(rows).to_csv(HERE / "reference_facts.csv", index=False)
print(pd.DataFrame(rows))
