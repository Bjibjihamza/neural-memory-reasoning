# Lab 10: why do changed ages hurt? (exploratory)

**Status: finished on 2026-12-27.** Full analysis and conclusions: `notebooks/10_attention_error_analysis.ipynb`.

## Exploratory, not confirmatory
| | Lab 09, confirmatory | Lab 10, exploratory |
|---|---|---|
| Written | before the results | **after** seeing them |
| Place | `experiments/lab09/`, closed | `experiments/lab10/` |
| Words in the paper | supported, not supported, inconclusive | suggests, is consistent with |

- Nothing is trained. The final checkpoints are only read.
- No Lab 09 file, hypothesis or verdict changes, also if this lab explains why a prediction failed.
- We search on **validation** questions, then check once on the test questions (exercise 8.1). That check uses the same trained models, so it is not a new confirmation. The seven claims were committed (`8e702a4`) before this check was run.
- No p-values here: many analyses were tried. Every seed is in the tables.

## Findings
3-hop, 5 seeds. "Anchor": the supporting fact about the object (QA1: the only supporting fact).

| | Finding | Status |
|---|---|---|
| F1 | In training, the anchor is never older than age 4. With 20 distractors it is older in 62% (QA1), 54% (QA2) and 35% (QA3) of the validation questions | counted |
| F2 | A gap of 5 just **after** the anchor costs much more than the same gap just **before** it. Test: QA1 56 points, QA2 28, QA3 13 | seen on validation, held on test |
| F3 | On QA2, accuracy is 97 to 100% up to anchor age 4 and about 70% at age 5: a step, not a slope | seen on validation, held on test |
| F4 | On QA2, hop 1 then reads an older take or drop of the same object | seen on validation; the loss of attention on the anchor held on test |
| F5 | Random-age training removes almost all of this difference (QA2: 0.9 points on test) | seen on validation, held on test |
| F6 | 74% of the QA2 errors are another place of the same person | validation only |

**Against our expectations**
- Our reason for the primary hypothesis of Lab 09 ("only 1% unseen ages") counted the wrong thing.
- On QA1, ages seen in training but never on the answer (5 to 9) hurt **more** than ages never seen (10 and above). Held on test.
- QA3 does not fit the simple picture: the score of hop 1 is nearly flat for ages 0 to 3, and the random-age models put only 51% of hop 1 on the anchor while answering 97% correctly.
- Changing only `T_A` or only `T_C` was not a valid test: it also breaks the robust models.
- Hop 1 is not the only problem: when it misses the anchor but reads the right person, only 59% of the answers are correct.

**Not explained:** QA2 still falls to 88% when the anchor keeps a known age, and a gap of 10 before the anchor costs 10 points on QA2 and 14 on QA3 (test). On QA3 the effect depends on the seed (5 to 21 points).

### Post-hoc check on the test questions
Same trained models, questions chosen after the Lab 09 results: **not a confirmation**. All seven claims held.

| Claim | Limit (points) | Test | Validation |
|---|---|---|---|
| C1 QA2, before − after, gap of 5 | each seed ≥ 20 | 28.4 (22.1 to 32.2) | 31.4 |
| C2 same, random-age training | ≤ 5 | 0.9 | 1.4 |
| C3 QA2, anchor age 4 − age 5 | ≥ 15 | 27.2 | 28.8 |
| C4 oldest anchor in clean stories (age) | ≤ 4 | 4 | 4 |
| C5 QA1, gap of 5 worse than gap of 10 | ≥ 10 | 25.3 | 26.2 |
| C6 QA3, before − after, gap of 5 | ≥ 5 | 12.7 (5.2 to 21.0) | 12.5 |
| C7 QA2, hop 1 attention lost by the anchor | ≥ 20 | 29.9 | 31.0 |

## Figures for the paper
In `results/`, SVG and PDF.

| Figure | Shows | Data |
|---|---|---|
| `fig10_anchor_ages` | Ages of the anchor in training and with 20 distractors | validation |
| `fig10_anchor_age_step` | The step between ages 4 and 5 | validation |
| `fig10_gap`, `fig10_gap_test` | The same gap after and before the anchor | validation, **test (post-hoc)** |
| `fig10_recency`, `_qa1`, `_qa3` | Score given by each age at each hop | validation |
| `fig10_example_failure`, `fig10_example_success` | Attention heatmaps of two questions chosen by a rule | validation |

Tables have the same prefix rule: files that start with `posthoc_test_` use test questions, all others use validation questions.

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

## Limits
- **The explanation is not complete.** When the anchor keeps a known age, QA2 still falls to 88.0% with shifted ages. Older sentences also change: with a gap of 10 before the anchor, QA2 falls to 89.6%.
- Shifting ages only in `T_A` or only in `T_C` also breaks the random-age models (81% and 74% on QA2). The two tables then disagree, so this test cannot blame one of them.
- Attention shows where the model reads. It does not prove a reasoning chain.
- The limit of age 4 comes from how these bAbI questions are generated. Other data may behave differently.

## Files
| File | Content |
|---|---|
| `results/` | Final tables and figures of the notebook |
| `explore.py` | The pilot script |
| `pilot/role_ages.csv` | Ages of the supporting facts by role |
| `pilot/interventions.csv` | Accuracy of each seed for each change of ages |
| `pilot/attention.csv` | Attention by hop and kind of sentence |
| `pilot/recency.csv` | Score of each age at each hop |
| `pilot/errors.csv` | Types of wrong answers |
| `pilot/fig10_pilot_recency`, `pilot/fig10_pilot_gap` | Figures (SVG, PDF) |
