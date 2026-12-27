# Lab 12.7: scientific audit of the manuscript

**Audited version:** tag `manuscript-draft-1` (commit `648704d`). **Date:** 2026-12-27. **Status:** findings only. The manuscript, the models, the frozen protocol and the Lab 09 results were not changed.

**Limit of this audit.** It was prepared with the same assistance that helped write the paper, so it is skeptical but **not independent**. Somebody who did not take part in the project should also read the paper. New literature was read in this depth: Du et al., abstract and the masking section (4.2); Liu 2026, abstract and the passages on masking; the others, abstract only.

## 1. Verdict
**Not ready for submission.** The numbers are reproducible and the verdicts follow the frozen rules. The main problem is the **novelty claim**: very close work was missed. No finding requires new training to be corrected; new training would only strengthen the paper.

| Severity | Meaning | Findings |
|---|---|---|
| **Critical** | a central claim cannot stay as written | 1 |
| **Major** | a reviewer could reject or strongly criticize because of it | 7 |
| **Moderate** | weakens a claim, or needs one clear sentence | 6 |
| **Minor** | wording, presentation, housekeeping | 6 |

## 2. Critical

### C1. The control is close to published work that we do not cite
- **Paper:** Section 9 calls the matched age-only control "our main methodological contribution". Section 2 says that the closest control (Levy et al., 2024) adds tokens, whereas ours adds nothing.
- **Problem:** [Du et al. (2025, Findings of EMNLP)](https://aclanthology.org/2025.findings-emnlp.1264) mask all distracting tokens in two language models, so that the model attends only to the evidence and the question, "identical to the short-context setting except for the increased distance" (Section 4.2). Accuracy still falls. This is the idea of our control: remove the content, keep the positions.
- **More:** [Liu (2026, preprint)](https://arxiv.org/abs/2611.04169) repeats that test by deleting the filler and advancing the position indices, and **criticizes it**: such gaps never occur in training, so their cost is not simply "the cost of length". A reviewer can use this argument against us.
- **What stays ours:** the setting (a memory network trained by us, 85 runs), unequal gaps between several facts taken from the real distractors of each question, both contrasts for the same questions, and the link with the ages seen in training.
- **A possible answer to Liu:** in MemN2N, a memory vector depends only on its own words and its own age. So the vectors of the original sentences are **exactly the same** in the age-only control and in the test with distractors; the added slots are the only difference. In a Transformer, this is not true in general. This argument is not in the paper and is probably the best defense of the control.
- **Fix (text only):** cite both, change "main methodological contribution" to an adaptation of a known idea to memory networks, and add the argument above.

## 3. Major

### M1. The central effect may depend on leaving out the original noise
We removed the 10% random noise of the original recipe, then found that the model is sensitive to ages. That noise exists to regularize the time vectors. A reviewer can say that we measured a weakness that we created. The paper admits this in several places, but it remains the largest **scientific** weakness.
- **Fix, text:** state in the Introduction that the size of the age contrast applies to no-RN training only.
- **Fix, new training (optional):** original RN, 3-hop, 3 tasks, 5 seeds: 15 runs, less than one hour on the same computer (estimate from 85 runs in 1 h 54 min). It would be a new, separately labeled experiment.

### M2. One draw of distractors
All results use distractor seed 42. The size of P may partly depend on it, and no interval includes this.
- **Fix, no training:** evaluate the existing models with new draws (for example 20) and report the spread as post-hoc. One full evaluation of 85 models took about 5 minutes here.

### M3. A sentence of the abstract can be read as false
"The same ordering holds in every seed of every configuration that learned its task." It follows "without this training", but a reader can take it as **all** configurations. With extended-RN it does not hold: for 1-hop on QA1, the content contrast is larger in all five seeds.
- **Fix:** "in every seed of every configuration **trained without it** that learned its task".

### M4. H3 is presented with less uncertainty than it has
The verdict "not supported" follows the frozen rule, which uses only the seed interval [6.4, 9.2]. But the story interval is [4.3, 11.4] and **contains the predicted 10 points**; an audit bootstrap over seeds and stories gives [4.0, 11.6]. The text gives only the seed interval.
- **Fix:** keep the verdict, report the story interval next to it, and say that a difference of 10 points is not excluded when the sample of stories is considered.

### M5. The rehearsal came minutes before the hypotheses
File times: the rehearsal outputs were written from 23:09 to 23:14. The hypotheses appear **for the first time** in the commit of 23:21 on the same evening; the previous protocol says "TO WRITE". The rehearsal contained QA2 and QA3 scores with distractors. Our record says that they were not looked at. The paper mentions the rehearsal but not this order.
- **Why it matters:** the confirmatory status of P, H2, H4b, H4c and H5 rests on that record.
- **In our favor:** rehearsal models had only 2 epochs and other seeds; the final training started at 23:22, after the freeze (23:21:04), and the test evaluation came after all training.
- **Fix:** state the order and the times in Section 5.2, and add the authors' own confirmation or uncertainty.

### M6. Related work misses recent, close papers

| Work | Why it matters |
|---|---|
| Du et al. (2025); Liu (2026) | see C1 |
| [Zhu et al. (2024), PoSE, ICLR](https://arxiv.org/abs/2309.10400) | training with **skipped position indices** to simulate longer inputs: the closest relative of extended-RN in language models |
| [Tian et al. (2025), Findings of ACL](https://aclanthology.org/2025.findings-acl.28) | the **distance between relevant facts** hurts language models; our gaps change these distances |
| [Gao et al. (2026, preprint)](https://arxiv.org/abs/2605.10828) | length against type of distractor; hard distractors matter most. Our distractors are easy |
| [Arjmandi (2026, preprint)](https://arxiv.org/abs/2608.03297) | another confound in long-context tests, on BABILong |

Liu and Gao et al. find that **competing content** matters most. This differs from our emphasis on ages and must be discussed: other models, other distractors.

### M7. Readers cannot verify the numbers today
The GitHub repository is already **public**, but it contains no predictions and no checkpoints, and it has **no license**. The paper says "public link to be decided". A fresh clone cannot run the check of the paper.
- **Fix:** see the [artifact plan](ARTIFACT_PLAN.md).

## 4. Moderate

| ID | Finding | Fix |
|---|---|---|
| **O1** | **No simple reference for "about 40%".** Answering with the last place mentioned gives 39.9% on clean QA2, the same as 1-hop (39.1%), and 1-hop gives that answer for 58% of the questions. On QA1 the rule gives 52.7%, on QA3 14.1% | give these values next to Table 3 |
| **O2** | **No test with random questions**, although a known shortcut exists for bAbI. It needs no training | run it as post-hoc, or keep the limitation |
| **O3** | **Extended-RN is trained on the range used in the tests** (0 to 20). This shows that covering the range helps, not that the model generalizes. The paper says it in Sections 4.4 and 7.3, not in the abstract | add "covering the tested range" to the abstract |
| **O4** | **The five differences of P look like two groups** (1.5, 2.3, 4.5 and 9.3, 9.3). The t interval assumes a normal distribution, which five values cannot support. The choice of five seeds was not based on a power analysis | one sentence in Section 6.3 |
| **O5** | **Only one order of the two changes.** Content is measured when accuracy has already fallen to 76.6%, so the comparison "ages > content" depends on this order | already disclosed; repeat it where the central observation is stated |
| **O6** | **Causal words.** "Costs", "the harm" and "the memory fails when" are used for ordered contrasts. The gap experiment supports causal wording for the trained models; the comparison of the two contrasts does not | check each use |

## 5. Minor

| ID | Finding |
|---|---|
| **N1** | The "independent" rule-based reader shares its sentence parser with the distractor generator (`world.py`). Write "separate" and mention it |
| **N2** | "This memory fails" is strong for a model that still answers 71% on QA2. Give the accuracy near the sentence |
| **N3** | `pyproject.toml` gives version ranges, no lock file. The paper lists the exact versions |
| **N4** | `README.md` is out of date: it says that the report is not done, and its folder name is wrong |
| **N5** | 21 pages and 12 figures: the course rules on length were never checked |
| **N6** | Holm (1979) could not be checked online automatically (JSTOR blocks it) |

## 6. Strength of the major claims

| Claim | Evidence | Audit |
|---|---|---|
| P: content costs 5.4 points beyond ages, QA2 | confirmatory | **Moderate.** Positive in all seeds; seeds and stories together [2.4, 8.6]; size uncertain, one draw, see M5 |
| 20 distractors reduce accuracy (H2) | confirmatory | **Strong** for these models and distractors |
| Extended-RN raises accuracy (H4) | confirmatory | **Strong** within the trained range; not new as a method |
| Predicted size of H3 not reached | confirmatory | **Moderate**, see M4 |
| H5 inconclusive | confirmatory | **Correct.** The paper does not overclaim |
| Ages > content, no-RN, all learned configurations | exploratory | **Strong as a description.** See the numbers below. Limited by M1 and O5 |
| The age of the anchor matters | post-hoc, controlled change | **Moderate to strong** for these models: only one age differs |
| Ages that never carried the answer are treated as irrelevant | post-hoc, interpretation | **Weak.** Plausible, untested, does not fit QA3. The paper says so |
| The control is a methodological contribution | argument | **Not as written**, see C1 |

**New audit numbers** (from the saved predictions; exploratory, not in the paper). Age contrast − content contrast at 20 distractors, no-RN, in points:

| Configuration | Mean | 95% over seeds | 95%, seeds and stories |
|---|---|---|---|
| QA1, 1-hop | 25.5 | 24.3 to 26.6 | 22.2 to 28.8 |
| QA1, 3-hop | 29.2 | 27.6 to 30.8 | 26.3 to 32.1 |
| QA2, 2-hop | 17.9 | 16.3 to 19.6 | 14.3 to 21.5 |
| QA2, 3-hop | 17.9 | 14.7 to 21.1 | 14.1 to 21.4 |
| QA3, 3-hop | 13.0 | 8.7 to 17.2 | 9.4 to 16.2 |

A bootstrap with only five seeds tends to give intervals that are too narrow. These are descriptions, not tests.

## 7. What passed

| Check | Result |
|---|---|
| Fresh clone from GitHub, final checkpoints added | all 85 models evaluated again in 4 min 41 s; accuracy file and all 85 prediction files **identical byte for byte** (same computer) |
| Analysis run again in that clone | hypothesis tables identical to the published ones |
| Tests of the code | 61 passed, 2 skipped |
| 758 numbers recomputed from raw predictions | all agree |
| Order of events | freeze 23:21:04, first training file 23:22:03, last 01:15, predictions 01:21 to 01:23. The seven claims (`8e702a4`, 02:02) come before the commit of their test check (02:13) |
| 13 QA1 test questions also in training | no effect: without them, contrasts of 31.3 and 1.9 instead of 31.1 and 1.9 |
| Failed predictions, inconclusive results, invalid test | all reported in the main text |

**Not checked:** training again from zero, another computer, and the post-hoc notebook of Lab 10 from a fresh clone.

## 8. Proposed order of corrections

| Step | Content | Training | Needs approval |
|---|---|---|---|
| 1 | Text: C1, M3, M4, M5, M6, O1, O3 to O6, N1, N2 | no | yes |
| 2 | Release of the artifacts and license: M7 | no | yes |
| 3 | New evaluations of the existing models, labeled post-hoc: M2 (new distractor draws), O2 (random questions) | no | yes |
| 4 | Original RN, 15 runs, new protocol written first: M1 | **yes** | yes, optional |

Steps 1 and 2 are the minimum before submission. Step 3 is recommended. Step 4 would answer the strongest scientific objection.
