# Inventory for the paper, Labs 01–11

**Date:** 2026-12-27. **Purpose:** everything we can use, with its status and its limits. This is **not** an outline: the structure and the story of the paper are still to be decided together.

## 1. How to read this page

| Mark | Meaning | Words allowed in the paper |
|---|---|---|
| **[C]** | **Confirmatory:** hypothesis written before the test set was opened | supported, not supported, inconclusive |
| **[C*]** | Confirmatory, but the effect had already been seen in development | confirmed on the test set |
| **[E]** | **Exploratory:** final test results outside the hypotheses | we observe |
| **[H]** | **Post-hoc:** analysis chosen after the results | suggests, is consistent with |
| **[D]** | **Development:** training and validation data only, often other settings | in development, we saw |
| **[M]** | Method: description, count or diagram, no result | — |

**Three rules**
1. Never put [D] numbers and test numbers in one table.
2. Every [H] sentence says that the analysis was chosen after the results.
3. Numbers come from the files listed here, never from memory.

## 2. Findings

### Confirmatory results
Source: [`hypothesis_table.csv`](../experiments/lab11/results/hypothesis_table.csv). Points, 5 seeds, 95% seed interval.

| ID | Finding | Mark | Verdict |
|---|---|---|---|
| **P** | On QA2, the content of 20 distractors costs 3-hop **5.4** points beyond the effect of ages (0.7 to 10.0; p = 0.032) | [C] | **supported, fragile** |
| H1a, H1b | On clean stories, 3-hop beats 1-hop by 60.7 points (QA2) and 52.7 (QA3) | [C*] | supported |
| H2a, H2b | With 20 distractors, 3-hop loses 28.6 points (QA2) and 13.9 (QA3) in total | [C] | supported |
| H3 | Ages cost 3-hop more on QA1 than on QA2, by 7.8 points (6.4 to 9.2). Predicted: at least 10 | [C] | **not supported** |
| H4a | Random-age training: +32.3 points with 20 distractors, 3-hop, QA1 | [C*] | supported |
| H4b, H4c | Same: +25.2 (QA2) and +12.7 (QA3) | [C] | supported |
| H5 | On QA2, 2-hop loses 5.4 points more than 3-hop (−1.7 to 12.6) | [C] | **inconclusive** |

### Other findings

| ID | Finding | Mark | Source |
|---|---|---|---|
| F1 | For 3-hop with standard training, ages cost more than content on the three tasks: 31.1 against 1.9 (QA1), 23.3 against 5.4 (QA2), 13.4 against 0.5 (QA3) | [E] | [`effects.csv`](../experiments/lab09/effects.csv) |
| F2 | With random-age training and 20 distractors, 3-hop keeps 99.4%, 96.4% and 92.7% (QA1, QA2, QA3) | [E] | [`main_table.csv`](../experiments/lab11/results/main_table.csv) |
| F3 | 1-hop does not learn QA2 or QA3 (about 40%), and Bag-of-Words learns no task (34 to 43%). Their small losses are not robustness | [E] | [`runs.csv`](../experiments/lab09/runs.csv) |
| F4 | 3-hop models that look the same on clean QA2 (99.8 ± 0.1) differ with distractors (71.2 ± 5.1). Random-age training removes this variation (96.4 ± 0.4) | [E] | `main_table.csv` |
| F5 | P is fragile. Seeds: 2.3, 1.5, 9.3, 9.3, 4.5. Without seed 44, 45 or 46, the interval includes 0. Sign-flip p = 0.0625, the smallest value possible with 5 seeds | [H] | [Lab 11](../experiments/lab11/README.md) |
| F6 | In training, the *anchor* (the supporting fact about the object; in QA1 the only fact) is **never older than age 4**. With 20 distractors it is older in 62%, 54% and 35% of the validation questions | [H] | [`role_ages.csv`](../experiments/lab10/results/role_ages.csv) |
| F7 | A gap of 5 ages just after the anchor costs more than the same gap just before it: 56 points (QA1), 28 (QA2), 13 (QA3), test questions | [H] | [`posthoc_test_interventions.csv`](../experiments/lab10/results/posthoc_test_interventions.csv) |
| F8 | On QA2, accuracy is 98 to 100% up to anchor age 4 and 69 to 75% at age 5: a step (test, gaps of 1 to 3) | [H] | [`posthoc_test_accuracy_by_anchor_age_qa2.csv`](../experiments/lab10/results/posthoc_test_accuracy_by_anchor_age_qa2.csv) |
| F9 | On QA2, hop 1 then moves to an older take or drop of the same object. Attention on the anchor: 97% to 68% (test) | [H] | [`posthoc_test_attention_qa2.csv`](../experiments/lab10/results/posthoc_test_attention_qa2.csv) |
| F10 | With random-age training, the difference of F7 almost disappears (0.9 points on QA2, test) | [H] | same file as F7 |
| F11 | 74% of the QA2 errors with shifted ages are another place of the same person: the order is lost, not the words (validation) | [H] | [`errors.csv`](../experiments/lab10/results/errors.csv) |
| F12 | `H` is needed for 3-hop to learn QA2 in all our development runs (0 of 9 without it, 10 of 10 with it and the final recipe) | [D] | [`convergence.csv`](../experiments/diagnostics/results/convergence.csv) |
| F13 | The age effect was first seen on QA1, with other settings and 3 seeds | [D] | [`age_shift_qa1.csv`](../experiments/diagnostics/results/age_shift_qa1.csv) |

### Results that contradict what we expected
The paper must keep these.

| ID | We expected | We found |
|---|---|---|
| X1 | Ages explain little on QA2, because only 1% of the sentences get an unseen age (our written reason for P) | Ages cost 23.3 points. We counted all sentences, not the ones that carry the answer |
| X2 | H3: ages cost at least 10 points more on QA1 than on QA2 | 7.8 points |
| X3 | More hops resist distractors better (proposal, H5) | Inconclusive: one seed goes the other way |
| X4 | Ages never seen are the worst | On QA1, ages 5 to 9, seen in training but never on the answer, hurt **more** than ages 10 and above |
| X5 | The same mechanism on every task | QA3 is less clear: the effect of F7 goes from 5 to 21 points between seeds, and good random-age models put only 51% of hop 1 on the anchor |
| X6 | Changing only `T_A` or only `T_C` shows which table is responsible | Invalid test: it also breaks the robust models |
| X7 | 3-hop beats 1-hop on QA2 with the first settings (Lab 07) | Both failed (39%) until `H` and the paper's recipe were added |

## 3. Figures
All are vector files (SVG and PDF). **Use** says if the figure is ready; it does not decide its place in the paper.

### Test results

| Figure | Shows | Mark | Use |
|---|---|---|---|
| [`fig09_accuracy`](../experiments/lab09/figures/fig09_accuracy.pdf) | Accuracy against distractors, 3 tasks × 2 trainings, all models, every seed | [E] data of the final test | ready |
| [`fig09_effects`](../experiments/lab09/figures/fig09_effects.pdf) | Age part and content part at level 20 | [E], contains P | ready |
| [`fig11_hypotheses`](../experiments/lab11/results/fig11_hypotheses.pdf) | The ten hypotheses, intervals and verdicts | [C] | ready |
| [`fig11_primary_sensitivity`](../experiments/lab11/results/fig11_primary_sensitivity.pdf) | How fragile P is | [H], with the two frozen intervals | ready |
| [`fig10_gap_test`](../experiments/lab10/results/fig10_gap_test.pdf) | The same gap after and before the anchor | [H] | ready |
| [`fig09_training`](../experiments/lab09/figures/fig09_training.pdf) | Validation accuracy of the 85 runs by epoch | [M] | ready, appendix size |

### Mechanism, validation questions

| Figure | Shows | Mark | Use |
|---|---|---|---|
| [`fig10_anchor_ages`](../experiments/lab10/results/fig10_anchor_ages.pdf) | Ages of the anchor, training against 20 distractors | [H] | ready |
| [`fig10_anchor_age_step`](../experiments/lab10/results/fig10_anchor_age_step.pdf) | The step between ages 4 and 5 (QA2) | [H] | ready |
| [`fig10_recency`](../experiments/lab10/results/fig10_recency.pdf) | Score given by each age, QA2, 3 hops | [H] | ready |
| [`fig10_recency_qa1`](../experiments/lab10/results/fig10_recency_qa1.pdf), [`fig10_recency_qa3`](../experiments/lab10/results/fig10_recency_qa3.pdf) | Same for QA1 (shows X4) and QA3 (shows X5) | [H] | ready |
| [`fig10_example_failure`](../experiments/lab10/results/fig10_example_failure.pdf), [`fig10_example_success`](../experiments/lab10/results/fig10_example_success.pdf) | Attention heatmaps of two questions chosen by a rule | [H] | ready; say how they were chosen |
| [`fig10_gap`](../experiments/lab10/results/fig10_gap.pdf) | Validation version of `fig10_gap_test` | [H] | appendix, or not needed |

### Diagrams and data description

| Figure | Shows | Mark | Use |
|---|---|---|---|
| [`fig08b_two_effects`](../reports/figures/conceptual/fig08b_two_effects.pdf) | Clean, age shift only, distractors | [M] | ready; explains the control |
| [`fig08a_distractor_insertion`](../reports/figures/conceptual/fig08a_distractor_insertion.pdf) | A story before and after 3 distractors | [M] | ready |
| [`fig07b_bow_loses_order`](../reports/figures/conceptual/fig07b_bow_loses_order.pdf) | Why Bag-of-Words cannot solve the tasks | [M] | ready |
| [`fig07a_three_architectures`](../reports/figures/conceptual/fig07a_three_architectures.pdf) | The three models | [M] | **to update:** no `H` matrix, no 2-hop |
| [`fig08_support_depth`](../experiments/diagnostics/lab08/fig08_support_depth.pdf) | Distance to the oldest supporting fact by level | [D], validation | ready |
| [`fig08_distractor_positions`](../experiments/diagnostics/lab08/fig08_distractor_positions.pdf) | Positions of the distractors | [D], validation | appendix |

### Older or development figures: history only

| Figure | Why it should not be used as a result |
|---|---|
| [`fig07_accuracy_by_task`](../experiments/diagnostics/lab07/fig07_accuracy_by_task.pdf), [`fig07_learning_curves`](../experiments/diagnostics/lab07/fig07_learning_curves.pdf) | One seed, Adam, no `H`: 3-hop fails on QA2 and QA3 |
| [`fig07_parameters`](../experiments/diagnostics/lab07/fig07_parameters.pdf) | **Outdated** counts. The final ones are in Table T6 |
| [`fig08_age_shift_control`](../experiments/diagnostics/lab08/fig08_age_shift_control.pdf) | One model, one seed |
| [`fig_age_shift_diagnostic`](../experiments/diagnostics/figures/fig_age_shift_diagnostic.pdf) | 3 seeds, old settings. Good only to tell how the control was found |
| [`fig09_dev_accuracy`](../experiments/lab09/development/fig09_dev_accuracy.pdf) | 2 development seeds, 10 epochs |
| [`fig10_pilot_gap`](../experiments/lab10/pilot/fig10_pilot_gap.pdf), [`fig10_pilot_recency`](../experiments/lab10/pilot/fig10_pilot_recency.pdf) | Replaced by the final Lab 10 figures |
| Lab 01 (2 bar charts) and Lab 06 (3 curves) | Only inside the notebooks, not exported. Table T5 gives the same data description |
| `reports/proposal/Multi-Hop Memory Network Diagram.png` | AI-assisted illustration of the proposal, not a diagram of our model |

## 4. Tables

| ID | Table | Mark | File | State |
|---|---|---|---|---|
| T1 | Accuracy of all models and conditions, mean ± standard deviation | [E] data of the final test | [`main_table`](../experiments/lab11/results/main_table.tex) (csv, tex) | ready |
| T2 | The ten hypotheses | [C] | [`hypothesis_table`](../experiments/lab11/results/hypothesis_table.tex) (csv, tex) | ready |
| T3 | Total, age and content parts of 3-hop, by seed | [E] | [`three_hop_parts_by_seed.csv`](../experiments/lab11/results/three_hop_parts_by_seed.csv) | data ready, no LaTeX |
| T4 | Sensitivity of P | [H] | [`posthoc_P_without_one_seed.csv`](../experiments/lab11/results/posthoc_P_without_one_seed.csv), [`posthoc_sign_flip.csv`](../experiments/lab11/results/posthoc_sign_flip.csv), [`posthoc_P_three_intervals.csv`](../experiments/lab11/results/posthoc_P_three_intervals.csv) | data ready, no LaTeX |
| T5 | Dataset, coverage, cut stories, overlap | [M] | Section 5, [`data_test.csv`](../experiments/lab09/data_test.csv) | numbers ready, no LaTeX |
| T6 | Models, parameters and recipe | [M] | Section 5, [protocol](EXPERIMENT_PROTOCOL.md), `configs/` | numbers ready, no LaTeX |
| T7 | The seven post-hoc claims and their test results | [H] | [`posthoc_test_claims.csv`](../experiments/lab10/results/posthoc_test_claims.csv) | data ready, no LaTeX |
| T8 | Attention by hop and kind of sentence | [H] | [`attention_by_kind.csv`](../experiments/lab10/results/attention_by_kind.csv) | data ready, no LaTeX |
| T9 | Convergence study, 132 runs | [D] | [`convergence.csv`](../experiments/diagnostics/results/convergence.csv), summary in [DECISIONS](DECISIONS.md) | appendix |
| T10 | Every seed, model and condition (620 rows) | [E] | [`results_test.csv`](../experiments/lab09/results_test.csv) | appendix or repository |

**Other data files,** not planned as tables: [`recency_curves.csv`](../experiments/lab10/results/recency_curves.csv), [`age_counts.csv`](../experiments/lab10/results/age_counts.csv), [`retrieval_qa2.csv`](../experiments/lab10/results/retrieval_qa2.csv), [`known_or_new_anchor_age.csv`](../experiments/lab10/results/known_or_new_anchor_age.csv) and [`one_table_qa2.csv`](../experiments/lab10/results/one_table_qa2.csv) (all [H], validation); [`three_hop_level20_by_seed.csv`](../experiments/lab11/results/three_hop_level20_by_seed.csv) ([E], test).

## 5. Method facts

**Data** (bAbI 1.2, `en-10k`, CC BY 3.0)

| | QA1 | QA2 | QA3 |
|---|---|---|---|
| Training / validation / test questions | 9,000 / 1,000 / 1,000 | same | same |
| Training / validation / test stories | 1,800 / 200 / 200 | same | same |
| Supporting facts | 1 | 2 | 3 |
| Sentences before the question, test average | 6.0 | 15.4 | 51.0 |
| Eligible test questions | 1,000 (100%) | 1,000 (100%) | 959 (95.9%) |
| Test questions with a story cut to 50 sentences | 0 | 6 | 387 |
| Test questions also in training (same story and question) | **13** | 0 | 0 |
| Share of distractors in the memory at level 20, validation | 78% | 59% | 35% |

**Models**

| | Bag-of-Words | 1-hop, 2-hop, 3-hop |
|---|---|---|
| Parameters QA1 / QA2 / QA3 | 2,016 / 3,360 / 3,456 | 8,192 / 9,984 / 10,112 (equal for all hops) |
| Main parts | mean of the words, one linear layer | sum of the words, temporal encoding with 70 ages, shared `A B C H W` |

- **Recipe:** SGD, learning rate 0.01 halved every 25 epochs, 60 epochs, batch 32, summed loss, gradient norm at most 40, no restart, epoch with the lowest clean validation loss.
- **Design:** 85 runs, seeds 42 to 46, all completed, none repeated, 1 h 54 min on a laptop processor (i5-10300H, 2 runs at a time, no graphics card).
- **Distractors:** movements of unrelated people, 0/5/10/20, nested, one draw (seed 42). A rule-based reader checks that the answer never changes.
- **Age-shift control:** clean story, with the ages that its sentences have in the longer story.
- **Statistics:** paired differences inside each seed, Student interval, bootstrap over stories, Holm over 9 secondary tests, predicted minimum sizes.
- **Dates and commits:** protocol frozen at `66c95f6`; runs trained at `a1bee59`; first formal test evaluation after that (`8f33316`); Lab 10 claims at `8e702a4` before their check.

## 6. Limitations

| ID | Limitation | It affects |
|---|---|---|
| L1 | **Five seeds.** The size of P depends on the seed, and a test without the normal assumption cannot reach 5% | P, H5 |
| L2 | **One distractor draw.** Its variation was never measured and is in no interval | all distractor results |
| L3 | **Simple distractors:** moves of unrelated people only | any general sentence on "distractors" |
| L4 | **Synthetic data.** The key fact is always close to the end. This property may itself create the age effect | F1, F6 to F10, any sentence on real language |
| L5 | **Age part and content part come from a subtraction.** They can interact, and they depend on the order of the two changes. They are contrasts, not independent causal effects | P, F1 |
| L6 | **1-hop fails on clean QA2 and QA3,** so 1-hop against 3-hop says nothing about robustness there | the original research question |
| L7 | **The mechanism is post-hoc,** on the same trained models and the same generator | F5 to F11 |
| L8 | **The mechanism is incomplete.** With a known anchor age, QA2 still falls to 88% (validation). A gap of 10 before the anchor costs 10 points on QA2 and 14 on QA3 (test) | F6 to F9 |
| L9 | "Before" also moves older rivals away, so the difference of F7 may be a little too large | F7 |
| L10 | **QA3 selection:** 41 questions removed, from longer stories (107 sentences against 49); 38.7% of the questions with a cut story | QA3 results |
| L11 | 13 QA1 test questions are also in training (official data, kept) | QA1 results |
| L12 | Not a full reproduction: no position encoding, no linear start, 60 epochs instead of 100, one small size | comparison with the original paper |
| L13 | Tasks differ in length and in share of distractors, so drops cannot be compared between tasks as if the difficulty were equal | H3, F1, F7 |
| L14 | Seeds 42 to 44 had been used in earlier labs with other settings | small |
| L15 | Attention shows where the model reads; it does not prove reasoning | F9, heatmaps |
| L17 | Random-age training is **not new**: the original paper already adds 10% of random empty memories to regularize `T_A`. Ours is a stronger variant | H4, F2, F10 |
| L16 | We do not know **why** the content effect of P differs between seeds | P |
| L18 | **Standard training is no-RN:** it omits the 10% random noise of the original recipe. We never trained that condition, so the age effect may be smaller with it | F1, H2, H4, any sentence on "MemN2N" |
| L19 | **No test with a random question.** Kaushik and Lipton (2018) reach 86% on QA2 that way with another memory network. 18% of our QA2 test questions mention only one object | the word "reasoning" |
| L20 | Extends L2: the seeds change **only the training**. One data split and one set of distractors | all intervals |
| L21 | **Lab 01 read the test files** to report their sizes and mean lengths, before the protocol. No answer distribution was looked at and no model was run on them before Lab 09. `RESULTS.md` and the protocol say "opened once"; the paper says "first formal test evaluation after the protocol freeze" | the description of the test set |

## 7. Differences between the proposal and the final work
The paper should follow the final work and, where useful, say what changed.

| Proposal | Final |
|---|---|
| 1-hop against 3-hop | 2-hop added on QA2, before any final run, because 1-hop fails there (ADR-017) |
| "Memory capacity will accommodate all sentences" | All distractors and supporting facts fit, but 38.7% of the QA3 test questions have a story cut to 50 sentences |
| More hops may reduce sensitivity to distractors | Inconclusive (H5) |
| Only distractors | Age-shift control and random-age training added after Lab 08 |
| Computer with an RTX 3060 | Final runs on an i5-10300H processor, without the graphics card |

## 8. What is still missing

| Need | Why |
|---|---|
| **More literature.** We have the two main sources (Sukhbaatar et al. 2015, Weston et al. 2015) and two background papers | Related work on distractors, robustness, position or length generalization, and attention as explanation has not been collected |
| Comparison with the published bAbI results | The values of the original paper must be read in the PDF, with their settings. Do not quote from memory |
| Architecture figure with `H` and 2-hop | `fig07a` shows the old model |
| LaTeX for T3 to T7 | Only T1 and T2 are exported |
| ACL-style template and bibliography file | Nothing exists yet |
| Course rules | Length, language, sections, and what to declare about tools and help used |

## 9. Decisions to take together before Lab 12
**Decided by the team on 2026-12-27:** the main message is the change of sentence ages in distractor tests; hops are the motivation; the mechanism is the exploratory explanation; the title stays. The other points are treated in the [paper plan](PAPER_PLAN.md), approved on the same day. The original questions are kept below.

1. **What is the main message?** The original question was about hops and distractors. The strongest effect we found is about sentence ages. P is supported but fragile, H5 is inconclusive, and the mechanism is post-hoc.
2. **Keep the title?** *"Investigating Distractors in Multi-Hop Reasoning"* does not mention ages.
3. **How much space for the post-hoc mechanism?** It is the most detailed part, and the least confirmed one.
4. **How to present the wrong prediction (X1)?** It can stay in the discussion, or be the turning point of the paper.
5. **Which figures in the main text?** 17 are ready. An 18–20 page paper can hold perhaps 6 to 8.
6. **What goes to the appendix?** Convergence study, development figures, results of every seed.
7. **Who writes which part?** Both authors must be able to defend every number.

## 10. Where the raw material is
- **In Git:** all tables, figures and scripts above.
- **Only on Hamza's computer:** checkpoints, predictions and attention weights in `outputs/`; checksums in [`outputs_sha256.txt`](../experiments/lab09/outputs_sha256.txt). Verified backup on drive D. A copy outside this computer is still missing.
- **Details:** [Lab 09](../experiments/lab09/RESULTS.md), [Lab 10](../experiments/lab10/README.md), [Lab 11](../experiments/lab11/README.md), [diagnostics](../experiments/diagnostics/README.md), [protocol](EXPERIMENT_PROTOCOL.md), [decisions](DECISIONS.md).
