# Lab 12.8: results of the follow-up experiments

**Status: finished on 2026-12-27, reviewed by Hamza, and integrated in the manuscript in Lab 12.9 (Section 9 and Appendix G).**
Label: **follow-up, rules fixed before running** ([protocol](../../docs/FOLLOWUP_PROTOCOL.md), frozen in commit `f205c18` before the first run). Same test questions as Lab 09, so this is **not an independent confirmation**. The ten verdicts of Lab 09 do not change.

All effects are in percentage points (pp). *Age contrast* = clean − age-only. *Content contrast* = age-only − distractors. They are ordered comparisons, not independent causes.

## Short answers

| Question | Answer by the frozen rule | What must be said with it |
|---|---|---|
| Does the age contrast remain with the original noise? (primary, O1 on QA2) | **At least 5 points**: 15.8 [14.7, 16.9] | The original noise removes about a third of it: 23.3 → 15.8 |
| Same question, QA1 | **At least 5 points**: 29.0 [28.3, 29.6] | Almost no reduction: 31.1 → 29.0 |
| Same question, QA3 | **Inconclusive**: 7.6 [4.99, 10.2] | The interval reaches just below 5. The noise removes 5.8 of 13.4 points |
| Do the verdicts depend on the distractor draw? | **All 8 quantities stable** | P is stable with the smallest number allowed: 16 of 20 draws |
| Is the age contrast larger than the content contrast on every draw? (no-RN) | **Stable in all 15 cases** | Same models and questions each time: not 300 independent successes |
| Do trained models use the question? | QA1: **yes**. QA2: **yes for 3-hop, mixed for 2-hop no-RN**. QA3: **mixed for all** | No model mostly ignores the question. No-RN models with 99.5–99.8% on the original questions follow only 49–58% of the new ones on QA2 |

---

## 1. Original random noise (12.8C)

![Original RN](figures/followup2_original_rn_preview.png)

*3-hop, distractor draw of Lab 09. (a–c) Mean accuracy of five seeds; thin lines are seeds; the axis starts at 0.6. (d–f) Contrasts at 20 distractors.*

Fifteen runs, all completed, none failed. The starting weights and the batch order of each run match its no-RN twin.

| 20 distractors | Clean, original RN | Age contrast: no-RN | original RN | extended-RN | Content contrast: no-RN | original RN | extended-RN |
|---|---|---|---|---|---|---|---|
| QA1 | 100.0% | 31.1 | **29.0** | 0.3 | 1.9 | 0.8 | 0.3 |
| QA2 | 99.8% | 23.3 | **15.8** | 2.4 | 5.4 | 5.3 | 1.1 |
| QA3 | 94.1% | 13.4 | **7.6** | 3.9 | 0.5 | 0.8 | 0.3 |

**O1, size.** *At least 5* on QA2 (primary) and QA1. **Inconclusive on QA3**: the lower seed limit is 4.99, or 4.84 with the mean of the new draws. We do not round this to "at least 5". Seed 43 has the smallest contrast (4.0) and also the lowest clean accuracy (84%); it stays in the analysis.

**O2, reduction.** *Yes* on the three tasks: 7.4 on QA2 [5.3, 9.6], 2.1 on QA1 [1.5, 2.7], 5.8 on QA3 [4.0, 7.7]; Holm p = 0.003 each. Every seed improves.

**O3, age against content.** *Yes* on the three tasks: 10.5, 28.1 and 6.8. The mean of the 20 new draws gives the same nine answers.

### The reduction depends on the distance
Share of the extended-RN reduction of the age contrast that the original noise also gives (description, no rule):

| Added distractors | QA1 | QA2 | QA3 |
|---|---|---|---|
| 5 | 38% | **83%** | 67% |
| 10 | 12% | 52% | 59% |
| 20 | 7% | 36% | 61% |

With 5 distractors on QA2, the original noise is nearly enough: the total loss is 2.1 points, against 10.2 without noise. **Our no-RN condition therefore exaggerates the fragility of a model trained with the published noise, most of all for small budgets.** This is a real weakness of the present draft.

### Unfavorable or contradictory points
1. **One prediction was only partly right.** We expected a gain "much smaller than with extended-RN". True on QA1 (7%), defensible on QA2 (36%), **wrong on QA3** (61%).
2. **"Age larger than content in every seed" does not extend to original RN.** It holds in 44 of 45 cases (task, seed, budget). The exception is QA2, seed 44, 5 distractors: age 1.2, content 1.3. The sentence of the paper is about no-RN and stays true there.
3. **The content contrast on QA2 does not shrink**: 5.3 with original RN, 5.4 without noise. Its seeds go from 0.6 to 8.3. Seeds move in both directions, so it is not a constant either. Extended-RN has 1.1.
4. Clean accuracy does not visibly change: 0.0, 0.0 and +0.2 points, with an interval of [−1.3, 1.7] on QA3.

### What it does not show
This is the original **noise** in **our** model. The published model also has position encoding, linear start, and more epochs. In QA1 its memory has 10 places, so its test ages stop at 10; ours continue. We cannot say how large the age contrast of the published model is.

---

## 2. Twenty new distractor draws (12.8B, part 1)

![Draws](figures/followup1_draws_preview.png)

*(a) The draws are averaged inside each seed; the interval uses five values. The number on the right counts the draws with the verdict of Lab 09. (b) Age minus content, no-RN, for the five configurations that learned their task.*

| | Lab 09 | Mean, 20 draws | Seed interval | Range of draws | Averaged label | Same label | Reading |
|---|---|---|---|---|---|---|---|
| **P** | 5.4 | 5.4 | [0.9, 10.0] | 4.3 to 6.2 | supported | **16/20** | stable |
| H2a | 28.6 | 28.6 | [22.5, 34.7] | 27.3 to 29.9 | supported | 20/20 | stable |
| H2b | 13.9 | 13.2 | [10.1, 16.4] | 12.1 to 14.9 | supported | 20/20 | stable |
| H3 | 7.8 | 6.3 | [4.8, 7.7] | 4.0 to 8.5 | not supported | 18/20 | stable |
| H4a | 32.3 | 30.2 | [29.8, 30.5] | 28.6 to 31.2 | supported | 20/20 | stable |
| H4b | 25.2 | 25.4 | [19.5, 31.4] | 24.2 to 26.5 | supported | 20/20 | stable |
| H4c | 12.7 | 12.7 | [9.1, 16.2] | 11.4 to 14.3 | supported | 20/20 | stable |
| H5 | 5.4 | 6.1 | [−1.1, 13.3] | 4.9 to 8.4 | inconclusive | 19/20 | stable |

**P.** Four draws (102, 111, 115, 117) are *inconclusive* because their mean is below 5 (4.8, 4.3, 4.8, 4.7). One more, and the reading would be *partly stable*. We had said that this was a realistic result, so "stable" is slightly better than we expected, but only just. Averaging 20 draws does **not** make the interval narrower: [0.9, 10.0] now, [0.7, 10.0] before. The uncertainty comes from training: the standard deviation is 3.7 points between seeds and 0.4 between draws. The size of P is as uncertain as before. In particular, we still cannot say that the effect is at least 5 points.

**H5.** Still *inconclusive*. Seed 45 is negative in 19 of the 20 draws. New draws cannot solve this; new training seeds could. One draw (106) gives *supported*, which shows that a lucky draw could have changed this verdict. The bootstrap that crosses seeds, draws and stories excludes 0 [1.2, 10.6], but the protocol says that this interval is probably too narrow with five seeds. We do not use it to change the reading.

**H3.** Still *not supported*, and further from its minimum of 10: 6.3 instead of 7.8. Two draws are inconclusive; none is supported.

**H4a: the draw of Lab 09 was favorable.** Its 32.3 is **above all 20 new draws** (28.6 to 31.2). The verdict is the same everywhere, but the paper should not present 32.3 as a typical value. For H2b and H3, Lab 09 is above 17 of the 20 draws. For P, it is in the middle (9 draws below).

**Central observation (exploratory).** Age is larger than content in all five seeds of every draw, for the five configurations and three budgets. The smallest mean difference is 2.9 points (QA3, 5 distractors), the largest 28.0 (QA1 3-hop, 20 distractors).

---

## 3. Random questions (12.8B, part 2)

![Random questions](figures/followup3_questions_preview.png)

*Only questions whose new answer exists and differs from the old one. Lines: range of the five seeds. Dashed: 50%, used by the frozen reading.*

| | Accuracy, original question | Gives the new answer | Keeps the old answer | Reading |
|---|---|---|---|---|
| QA1 1-hop, no-RN / extended | 100 / 100 | 88.0 / 100 | 6.5 / 0 | mostly follows |
| QA1 3-hop, no-RN / original / extended | 100 / 100 / 100 | 93.5 / 97.5 / 100 | 2.4 / 0.9 / 0 | mostly follows |
| QA2 2-hop, no-RN | 99.5 | **48.6** (45.6–51.0) | 28.6 | **mixed** |
| QA2 2-hop, extended | 99.7 | 83.1 | 7.8 | mostly follows |
| QA2 3-hop, no-RN | 99.8 | **57.8** (51.0–70.2) | 24.2 | mostly follows |
| QA2 3-hop, original / extended | 99.8 / 100 | 66.9 / 84.5 | 16.5 / 7.5 | mostly follows |
| QA3 3-hop, no-RN / original / extended | 93.0 / 92.3 / 96.3 | 42.4 / 42.6 / 44.2 | 21.3 / 21.0 / 21.1 | **mixed** |
| BoW and unlearned 1-hop (QA2, QA3) | 23–40 | 26–34 | 17–31 | mixed |

**Main reading.** The models that learned their task react to the question: coincidence explains at most 1.7% of the new answers. No model mostly ignores the question.

**Negative result.** On clean stories without any distractor, no-RN models with about 99.5% accuracy on QA2 answer only half to 58% of the new questions. **High clean accuracy did not mean that the model can answer any question about the story.** In about a quarter of the cases, the model keeps the old answer.

**QA3.** At most 44% follow the new question, and the training condition makes almost no difference. The group is small (212–233 of 1,000) and not representative, as the protocol says. The word "mixed" for QA3 must not be hidden behind the QA1 result.

**BoW and 1-hop.** On QA2 their new answers are at the level of coincidence (BoW 29.4 against 28.1; 1-hop no-RN 31.6 against 32.0), so there they show almost no reaction to the question. The frozen rule calls this *mixed*, because neither share passes 50%.

**Not measured.** These shares say nothing about multi-hop reasoning, and they are not comparable with Kaushik and Lipton (2018), who also trained on random questions.

---

## 4. Unplanned analysis: the age of the needed fact

**Post-hoc. Written after seeing sections 1 to 3, no decision rule** ([unplanned.py](unplanned.py)). It uses the saved predictions only. *Anchor*: the supporting fact about the object (QA1: the last move of the person).

![Unplanned](figures/followup4_unplanned_anchor_age_preview.png)

*3-hop. (a–c) Age-only control at 20 distractors. (d) New questions on clean QA2 stories, with normal ages.*

| Correct answers, 3-hop | Anchor age | no-RN | original RN | extended-RN |
|---|---|---|---|---|
| QA2, age-only control | 0–4 | 90.5% | 94.3% | 99.2% |
| | 5–7 | 60.3% | **85.5%** | 99.0% |
| | 8+ | 67.3% | 68.1% | 94.1% |
| QA2, new question, clean story | 0–4 | 85.7% | 80.4% | 80.5% |
| | 5–7 | 37.9% | **82.5%** | 94.3% |
| | 8+ | 35.4% | 36.7% | 82.4% |

On QA2, the original noise helps where it adds training examples: anchor ages 5 and 6. At age 8 and more it changes almost nothing. This *suggests* why it helps with 5 distractors and much less with 20. Part of the "does not follow the question" result also *appears related* to old facts: in QA1, all learned models answer 100% of the new questions with an anchor of age 0–4.

**Panel (d) is useful for the paper's argument.** There, no age was changed by us and no sentence was added. The low accuracy for old anchors also appears with natural ages. The new question is still an unusual input, so this is a second indication, not a proof.

**What this explanation does not cover**
- QA3: original RN also gains at age 8 and more (66.7 → 79.1%), where almost no anchor occurred in its training (corrected on 2026-12-27: the exact replay finds a few at ages 8 and 9, about 1 in 45,000 presentations; see the [corrigendum](../../docs/FOLLOWUP_CORRIGENDUM.md)).
- QA1: at ages 5–7, original RN gains little (30.0 → 35.2%). Only 1.1% of its training questions have an anchor older than 4, which may be too few.
- QA1: no-RN is **better** at 8+ (67%) than at 5–7 (30%). "Older is worse" is false.
- QA2, new questions with a recent anchor: 14 to 20% remain wrong with **every** training. Age does not explain these errors.
- Questions with an old anchor also differ in other ways, such as story length.

---

## 5. Predictions against results

| Written before the runs | Result |
|---|---|
| O1 *at least 5* on QA2 | Correct |
| O2 *yes* | Correct on the three tasks |
| O2: gain much smaller than extended-RN | Correct on QA1, partly on QA2, **wrong on QA3** |
| O3 *yes* on QA1 and QA2; unsure about QA3 | Correct; also *yes* on QA3 |
| P may be partly stable or not stable | Did not happen, by one draw |
| Central observation stable | Correct |
| H5: no expectation | Still inconclusive |

## 6. Overall interpretation
1. **The main finding of the paper survives its most serious objection, in a weaker form.** The large age contrast is not only a product of leaving out the published noise: 15.8 of 23.3 points remain on QA2, 29.0 of 31.1 on QA1. On QA3 the size is open.
2. **The size reported for no-RN is not the size for the original recipe.** Part of the loss, and most of it for 5 distractors on QA2, disappears with a technique known since 2015.
3. **What seems to matter is which ages were trained, not the presence of noise.** This is post-hoc, incomplete, and not new: training over the tested range of positions is an existing idea.
4. **The choice of distractor draw was not the weak point. The number of training seeds is.** Draws move P by about 0.4 points, seeds by 3.7.
5. **Clean accuracy hides a second weakness**: many new questions about the same story fail. It limits any statement about reasoning.

## 7. Limits
Same test questions as Lab 09, used again. One data split. Five training seeds. One kind of easy distractor. The random-question test uses unusual inputs. Questions and predictions were written with knowledge of Labs 09 to 11. The second author has not yet confirmed reading the protocol.

## 8. What the frozen consequences require in the paper (done in Lab 12.9)

| Place | Change |
|---|---|
| Abstract, and every place that says it | Replace "we did not test the original regularization" |
| Sections 1, 7, 9, conclusion | "The age contrast also appears with the original noise in our implementation", **with** the reduction (23.3 → 15.8) and the inconclusive QA3 |
| Section 6 | P: stable, 16 of 20 draws, same wide interval. The verdict stays "supported" |
| Section 6, H4a | Say that the draw of Lab 09 was above all new draws |
| Section 7 | "In every seed of every configuration" can stay for no-RN. Add the one exception for original RN |
| Section 9 | H5 needs new training seeds, not new draws |
| Section 10 | Remove "one draw" as an open limitation; keep five seeds; add the random-question result |
| New subsection or appendix | Follow-up results, clearly apart from the confirmatory study |

## 9. Checks
- 15 of 15 runs completed. The pairing with no-RN was verified before the evaluation.
- In every draw, the 155 clean prediction arrays are identical to Lab 09.
- [cross_check.py](cross_check.py) computes 134 results a second time from the raw predictions, without the analysis code: means, seed intervals, shares. Largest difference: 4 × 10⁻¹² points. It does not repeat the story and crossed bootstraps.
- Checksums of the Lab 09 result files are the same before and after. `src/`, `configs/`, `experiments/lab09/` and the two frozen follow-up scripts did not change.
- No deviation from the protocol. Section 4 is an addition, not part of it.

## 10. Files
| File | Content |
|---|---|
| `results_original_rn.csv` | Accuracy of the 15 new runs, every condition |
| `draws.csv`, `draws_each.csv` | All quantities; each draw with its five seeds |
| `original_rn.csv` | O1 to O3 and all described contrasts, for the Lab 09 draw and the 20 new draws |
| `questions.csv`, `questions_each_seed.csv` | Random questions, every measure and seed |
| `unplanned_by_anchor_age.csv` | Section 4 |
| `tables/` | Five tables as CSV, Markdown and LaTeX, with every seed |
| `figures/` | Four figures as PDF, SVG and previews (color, gray) |
| `outputs_sha256.txt` | Checksums of the checkpoints and predictions, which are not in Git |

```powershell
python experiments/lab12_followup/followup_analysis.py
python experiments/lab12_followup/cross_check.py
python experiments/lab12_followup/unplanned.py
python experiments/lab12_followup/make_figures.py
```
