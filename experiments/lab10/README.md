# Lab 10: why do changed ages hurt? (exploratory)

**Status: prepared, exercises not solved.** Notebook: `notebooks/10_attention_error_analysis.ipynb`.

> This page and `explore.py` contain a solution and its results. Finish the notebook first.

## Exploratory, not confirmatory
| | Lab 09, confirmatory | Lab 10, exploratory |
|---|---|---|
| Written | before the results | **after** seeing them |
| Place | `experiments/lab09/`, closed | `experiments/lab10/` |
| Words in the paper | supported, not supported, inconclusive | suggests, is consistent with |

- Nothing is trained. The final checkpoints are only read.
- No Lab 09 file, hypothesis or verdict changes, also if this lab explains why a prediction failed.
- We search on **validation** questions, then check once on the test questions (exercise 8.1). That check uses the same trained models, so it is not a new confirmation. **It has not been run yet.**
- No p-values here: many analyses were tried. Every seed is in the tables.

## Pilot, 2026-12-27
`python experiments/lab10/explore.py`, 3-hop, 5 final seeds, validation questions, about 2 minutes. Output: `pilot/`. It shows that the questions of the lab can be answered.

**Main observation.** We had counted the ages of *all* sentences. What seems to matter is the age of the sentences that carry the answer. Call *anchor* the supporting fact about the object (in QA1, the only supporting fact). In the 9,000 training questions of each task, the anchor is **never older than age 4**. With 20 distractors, it is older in 62% (QA1), 54% (QA2) and 35% (QA3) of the validation questions.

| QA2, 3-hop | Standard | Random-age |
|---|---|---|
| Normal ages | 99.3% | 99.9% |
| Ages of the story with 20 distractors | 73.9% | 97.2% |
| Gap of 5 just **after** the anchor (it gets older) | **65.5%** | 98.5% |
| Same gap just **before** the anchor (it keeps its age) | **96.9%** | 99.9% |
| Attention of hop 1 on the anchor, normal ages | 97% | 96% |
| Same, ages of the story with 20 distractors | 66% | 95% |

- **Temporal embeddings.** With standard training on QA2, the score that hop 1 gives to an age falls from age 0 to 8, then rises again: old sentences look recent. With random-age training it falls until about age 20.
- **Hop 1 on QA2 then reads another take or drop of the same object** (3% of its attention with normal ages, 31% with shifted ages).
- **Errors:** 963 of 1,306 wrong answers on QA2 are another place of the same person. The model loses the order, not the words.
- **QA1 and QA3** show the same difference between the two gaps: 40.2% against 98.0%, and 76.8% against 89.3%.

## What the pilot does not show
- **The explanation is not complete.** When the anchor keeps a known age, QA2 still falls to 88.0% with shifted ages. Older sentences also change: with a gap of 10 before the anchor, QA2 falls to 89.6%.
- Shifting ages only in `T_A` or only in `T_C` also breaks the random-age models (81% and 74% on QA2). The two tables then disagree, so this test cannot blame one of them.
- Attention shows where the model reads. It does not prove a reasoning chain.
- The limit of age 4 comes from how these bAbI questions are generated. Other data may behave differently.

## Files
| File | Content |
|---|---|
| `explore.py` | The pilot, and a solution of the exercises |
| `pilot/role_ages.csv` | Ages of the supporting facts by role |
| `pilot/interventions.csv` | Accuracy of each seed for each change of ages |
| `pilot/attention.csv` | Attention by hop and kind of sentence |
| `pilot/recency.csv` | Score of each age at each hop |
| `pilot/errors.csv` | Types of wrong answers |
| `pilot/fig10_pilot_recency`, `pilot/fig10_pilot_gap` | Figures (SVG, PDF) |
