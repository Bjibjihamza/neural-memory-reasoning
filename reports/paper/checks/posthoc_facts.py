"""Facts for the post-hoc section. Runs no model: only the validation stories and the changed ages are read.

python reports/paper/checks/posthoc_facts.py      writes posthoc_facts.csv next to this file

- The gaps "just after" and "just before" the anchor give different ages to one sentence only: the anchor.
- Reference for the error types: share of the five wrong places where the person of the anchor has been in the story.
  It assumes that each wrong place is equally likely. It is not a significance test and not a model of how the networks guess.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/lab10")]
from explore import PAD_ID, TASKS, move_ages, parse_sentence, pd, prepare, supporting_slots, torch  # noqa: E402

rows = []
for task in TASKS:
    data = prepare(task)
    valid = (data["stories"] != PAD_ID).any(dim=-1)
    for amount in (1, 2, 3, 5, 10):
        different = (move_ages(data, amount, "after") != move_ages(data, amount, "before")) & valid
        assert (different.sum(dim=1) == 1).all() and (different.int().argmax(dim=1) == data["anchor"]).all()
    shares = []
    for versions, answer in zip(data["versions"], data["answers"]):
        facts = [parse_sentence(s) for s in versions[0]["context"]]
        person = facts[supporting_slots(versions[0])[0]]["person"]
        places = {f["thing"] for f in facts if f["action"] == "move" and f["person"] == person}
        shares.append(len(places - {data["words"][int(answer)]}) / 5)
    rows.append({"task": task, "questions": len(shares), "sentences whose age differs between the two gaps": 1,
                 "wrong places where the same person has been": sum(shares) / len(shares)})
pd.DataFrame(rows).to_csv(HERE / "posthoc_facts.csv", index=False)
print(pd.DataFrame(rows))
