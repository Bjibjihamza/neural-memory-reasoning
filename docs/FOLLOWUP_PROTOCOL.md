# Follow-up protocol (Lab 12.8B and 12.8C)

**Status: FROZEN on 2026-12-27.** Nothing described here had been run at this moment. The commands work only when this file and the two scripts are committed. The draft is in commit `353ac98`.

Scripts: `experiments/lab12_followup/followup.py` (runs) and `followup_analysis.py` (analysis). Both are written before any follow-up result.

## What these experiments are
- They answer questions raised by the audit ([PAPER_AUDIT.md](PAPER_AUDIT.md), O2 and M2), **after** we saw all results of Labs 09 to 11. Paper label: **follow-up, rules fixed before running**.
- They use the same test questions as Lab 09. They are **not an independent confirmation**.
- **The ten verdicts of Lab 09 never change.** Frozen files (`docs/EXPERIMENT_PROTOCOL.md`, `src/`, `configs/`, `experiments/lab09/`) are only read. New outputs go to separate folders.
- Every value is reported, including those that weaken the paper. No draw, seed or run is replaced, added or removed after a result is seen.

| | 12.8B, new draws | 12.8B, random questions | 12.8C, original RN |
|---|---|---|---|
| Question | Do the results depend on the one distractor draw? | Do the models use the question? | Does the age contrast remain with the published noise? |
| Training | none | none | 15 new runs |
| Models | 85 of Lab 09, and the 15 of 12.8C | the same 100 | 3-hop, QA1, QA2, QA3 |
| Seeds | distractor draws 101 to 120 | question draws 201 to 205 | training seeds 42 to 46 |

**Order:** train 12.8C, evaluate 12.8C, new draws, random questions, analysis. All results are read together at the end.

---

## 12.8B, part 1: twenty new distractor draws

**Method.** The generator of Lab 08, unchanged, with distractor seeds 101 to 120. Budgets 5, 10, 20 and the matching age-only control. Same eligible questions (eligibility does not depend on the draw). All integrity checks of Lab 09 run on every draw; a failure stops the program. Draw 42 is never part of the average.

**Quantities.** P, H2a, H2b, H3, H4a, H4b, H4c and H5 (H1 uses clean stories only), and the exploratory central observation: age contrast minus content contrast, for the five no-RN configurations that learned their task, at budgets 5, 10 and 20.

**The unit of replication is the training seed.** The 20 draws are tested on the same trained models and the same test questions. They are repeated measurements, **not** new training runs. So the draws are averaged inside each seed first, and every interval and test uses **five** values, never 100. The number of draws with a given label is a description, not a test and not a probability. More draws reduce the uncertainty about the distractors only; they do not reduce the uncertainty about training.

**Analysis**, for each quantity:
1. Average over the 20 draws inside each training seed, then apply the rules of Lab 09 to these five values (same minimum, seed interval, story interval, Holm). This gives an *averaged label*.
2. Apply the same rules to each draw alone. This gives 20 labels.
3. Report smallest and largest draw mean, the number of draws that reach the minimum, the position of draw 42, and the standard deviations of seed, draw and rest (descriptive).
4. Report a 95% bootstrap interval that draws training seeds, distractor draws and stories together (10,000 draws, seed 0). With five seeds it is probably too narrow.

**Fixed reading**

| Reading | Rule |
|---|---|
| **Stable** | averaged label = Lab 09 verdict, and at least 16 of the 20 draws have this label |
| **Partly stable** | averaged label = Lab 09 verdict, but fewer than 16 draws have it |
| **Not stable** | averaged label differs from the Lab 09 verdict |

For age minus content, the label of a draw is "larger in all five seeds"; the averaged label also needs both intervals above 0. The number 16 is our choice.

**What we expect.** P was 5.4 points, very close to its minimum of 5. A small change can move it below 5, so *partly stable* or *not stable* is a realistic result for P. We expect the central observation to be stable. We have no expectation for H5.

**Consequences for the paper**
- P not stable: the abstract, Section 6.3 and the conclusion must say that the supported verdict depends on the distractor draw.
- Central observation not stable for a configuration: the sentence "in every seed of every configuration" is restricted in the abstract, Section 7 and the conclusion.
- H5 with an averaged label "supported": reported as a reason for a new study, not as an answer.

## 12.8B, part 2: random questions

**Method.** For each of the 1,000 test questions of a task, the question is replaced by the question of another random test example, always with a different text. The story stays the same. Five assignments. Clean stories, normal ages, no distractors.

**Coinciding answers.** The rule-based reader answers the new question from the sentences in memory. The new answer can be the same place as the old one. Such a question cannot show whether the model used the question, and a simple count of "still gives the old answer" would be too high. We therefore split all questions into three groups, and use only the first for the reading:
1. **Main group:** the new answer exists and differs from the old answer.
2. **Same answer:** reported apart, as accuracy.
3. **No answer** in the story: reported apart.

A model can also give the new answer by chance. As a reference, we count how often the *same model* gives the new answer in the main group when it is asked the **original** question. Size of the main group, counted without any model:

| | QA1 | QA2 | QA3 |
|---|---|---|---|
| Questions in the group, range over the five assignments | 534–587 | 325–341 | 212–233 |

**Measures**, averaged over the five assignments, with every seed: in the main group: share that gives the new answer, its coincidence reference, share that keeps the old answer, other answers, share of unchanged predictions, and accuracy on the original questions. The five assignments use the same models, so they are averaged inside each seed. The share of old answers over all questions is given only next to the size of the same-answer group.

**Fixed reading:** *mostly follows the question* if the new answer is given in more than 50% of the group in all five seeds; *mostly ignores the question* if the old answer is kept in more than 50% in all five seeds; otherwise *mixed*.

**Limits, to be written in the paper**
- Kaushik and Lipton (2018) **trained and tested** on random questions. They measure how much can be learned without the question. We do not retrain, so we measure something else: whether trained models react to the question. Our numbers must not be compared with their 86% on QA2.
- Following the question does not prove multi-hop reasoning.
- In QA3 a new question often does not fit the story, so the group is small and not representative.

---

## 12.8C: the original random noise

**Reason.** Our reference condition, no-RN, omits the random noise of Sukhbaatar et al. (2015). The large age contrast may partly come from this choice. This is the most serious open question about the paper.

**The noise**, from the released code ([MemN2N-babi-matlab/train.m](https://github.com/facebook/MemNN/blob/master/MemN2N-babi-matlab/train.m), read on 2026-12-27; `randomize_time = 0.1`):
1. For a story of `n` sentences in memory, draw `b` uniformly in 0..ceil(0.1 n).
2. The sentences keep their order and take a random subset of `n` ages among the `n + b` ages.
3. An age beyond the memory size becomes the largest age. The memory size is min(50, longest story): 10 in QA1, 50 in QA2 and QA3.
4. New noise for each question at each epoch. Validation and test use normal ages.

**Paired design.** Each run is the twin of the no-RN run with the same seed: same starting weights, same order of batches, same test questions, same distractors. Only the ages differ. The noise uses a separate generator, so drawing it changes nothing else. The program saves the starting weights (checksum) and the state of the batch generator, and refuses to evaluate a run that is not paired. All comparisons with no-RN and extended-RN are differences **inside a seed**.

**What stays as in Lab 09.** Everything else: 3-hop, same settings, 60 epochs, same starting weights and batch order as no-RN for the same seed, checkpoint with the lowest clean validation loss. Ages use their own generator (training seed + 2000).

**What still differs from the published recipe.** No position encoding, no linear start, layer-wise sharing, d = 32, 60 epochs instead of 100, batches without repetition. So this tests the **original noise in our implementation**, not the complete published model.

**Runs.** 15, seeds 42 to 46. No restart for a poor result. An interrupted run starts again from its first epoch and gives the same model. A run whose loss is not finite is reported as failed; its task then gets no answer.

**Test.** Draw 42 and the age-only control, exactly as in Lab 09. The mean of the 20 new draws is reported next to it.

**Questions**, 3-hop, 20 distractors:

| | Question | Quantity | Answer |
|---|---|---|---|
| **O1** | How large is the age contrast with original RN? | clean − age-only | *at least 5 points* if both intervals are entirely above 5; *below 5 points* if both are entirely below 5; otherwise *inconclusive* |
| **O2** | Does original RN reduce the age contrast? | age contrast, no-RN − original RN, same seed | *yes* if all five differences are positive, both intervals are above 0 and Holm p < 0.05; *opposite* if both intervals are below 0 and Holm p < 0.05; otherwise *inconclusive* |
| **O3** | Is the age contrast still larger than the content contrast? | age − content | same rule as O2 |

- **Primary: O1 on QA2.** Secondary: O1 on QA1 and QA3, O2 and O3 on the three tasks (six tests, corrected together with Holm).
- Intervals: seed interval and story interval of Lab 09. Here the interval, not only the mean, is compared with 5 points. This is stricter than the rule of Lab 09.
- Mean clean accuracy below 80%: O1 to O3 are *not interpretable* for this task.
- Described without an answer: total, age and content contrasts at 5, 10, 20; accuracy against no-RN and extended-RN on clean stories and with 20 distractors.

**What we expect, and why.** We counted the ages in the training data, without any model. With no-RN the anchor (the supporting fact about the object) is never older than age 4. The original noise changes this very little:

| | QA1 | QA2 | QA3 |
|---|---|---|---|
| Training questions with the anchor older than age 4 | 1.1% | 4.0% | 4.2% |
| Oldest anchor age in training | 5 | 6 | 7 |
| Test questions whose anchor is older than that, 20 distractors | 55% | 37% | 14% |

We therefore predict: O1 *at least 5 points* on QA2; O2 *yes*, but with a gain much smaller than with extended-RN; O3 *yes* on QA1 and QA2. We are least sure about QA3.

**Consequences for the paper**
- O1 *at least 5*: "the age contrast also appears with the original noise in our implementation". Still no statement about the complete published model.
- O1 *below 5*: the abstract, Sections 1, 7, 9 and the conclusion must say that the large age contrast belongs to training **without** the original noise, and that the known regularization mostly removes it.
- O1 *inconclusive*: reported as open, with every seed.
- The sentence "we did not test the original regularization" is replaced in all cases.

---

## Limits shared by all parts
Same test questions as Lab 09, already used several times. One data split. Five training seeds. One kind of easy distractor. Questions and predictions written with knowledge of Labs 09 to 11.

## Tests done before the freeze
`followup.py check` and `followup_analysis.py check`. They give no new test result:
- the noise has the same age distribution as a direct translation of the released code (40,000 draws, four story lengths);
- when the noise is drawn but not used, our loop gives **exactly** the weights of the frozen loop (development seed 1, 2 epochs, three tasks); the noisy run has the same starting weights and batch order;
- draw 42 gives **exactly** the predictions of Lab 09 (620 arrays);
- the analysis finds the known values of Lab 09 again when it is given Lab 09 data.

The noise was also trained for 2 epochs with development seed 1 on each task, in a temporary folder, only to test that it runs. No accuracy was displayed.

## Commands, after approval
| Step | Command | Time on this computer |
|---|---|---|
| 1 | `followup.py train --jobs 2` | about 25 minutes |
| 2 | `followup.py evaluate` | a few minutes |
| 3 | `followup.py draws` | about 35 minutes |
| 4 | `followup.py questions` | a few minutes |
| 5 | `followup_analysis.py` | a few minutes |

Times are estimates from Lab 09 training times and from one timed draw (83 seconds for 85 models).

## Approval
- [x] Seeds, quantities, rules and consequences approved by Bjibji Hamza after reading the draft
- [x] File and scripts committed before the first run
- [ ] Reading by the second author: to be confirmed by the authors

**Changes between the draft and the freeze**, requested in the review, before any run: the unit of replication is stated explicitly; the random questions are split into three groups, with a reference for coincidences; the pairing of the original-RN runs is saved and verified by the program. Seeds, quantities and decision rules did not change.

## Changes after the freeze
**2026-12-27, after the results: correction of a background count. No rule, seed, run or answer changes.** The table under "What we expect, and why" gives 5 / 6 / 7 as the oldest anchor age in training with the original noise. Replaying the exact noise of the 15 runs (`reports/paper/checks/followup_facts.py`) gives 5 / 8 / 9. Ages above 6 are very rare: 0.01% (QA2) and 0.04% (QA3) of the training presentations. The share older than age 4 is 1.1% / 4.1% / 4.4% instead of 1.1% / 4.0% / 4.2%. The table above is left as it was frozen.
