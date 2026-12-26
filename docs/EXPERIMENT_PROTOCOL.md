# Experimental protocol

**Status: FROZEN on 2026-12-26, commit `66c95f6`.** All settings are approved ([DECISIONS.md](DECISIONS.md)). The method must not change after the test set is opened. A later correction or addition is written in *Changes after the freeze*, with its reason.

The same values are in `configs/`. If they ever differ, stop and correct them before running.

## Goal
Measure the effect of memory hop count on multi-fact QA accuracy under varying distractor counts, and separate the effect of **distracting content** from the effect of **changed sentence ages**.

## Hypotheses
Written on 2026-12-26, before any final run and before the test set was opened. The same definitions are in `experiments/lab09/analyze.py`, which was also written before.

**What we already knew.** On QA1 validation data we had seen the age effect and the effect of random-age training: hypotheses about QA1 are **confirmations**. On clean QA2 and QA3 validation data we had seen that 3-hop learns and 1-hop does not: H1 is a **confirmation** too. We had never measured distractors or the age control on QA2 or QA3: these are **real predictions**.

Notation, for one run: `clean` = accuracy at level 0; `D20` = accuracy with 20 distractors; `A20` = accuracy of the age-shift control at level 20. Total drop = `clean - D20`. Age part = `clean - A20`. Content part = `A20 - D20`. All on test questions, standard training unless stated.

### Primary comparison
**P. 3-hop, QA2, 20 distractors: the content part is at least 5 points.**
- Question: does irrelevant *content* hurt a model that solves multi-fact questions, beyond the change of ages?
- Reason: softmax shares attention among all sentences, so 20 more sentences dilute it at every hop, and they look like the movement facts that the second fact of QA2 needs. Only 1% of the original QA2 sentences get an age never seen in training, so ages alone should explain little.
- Why this one: 3-hop is the main model that learns QA2, and QA2 needs several facts. 1-hop vs. 3-hop cannot measure robustness there, because 1-hop does not solve the clean task.

### Secondary hypotheses
| ID | Comparison | Prediction | Reason | Status |
|---|---|---|---|---|
| H1a, H1b | 3-hop − 1-hop, clean, QA2 and QA3 | at least 20 points | several facts need several reads | confirmation |
| H2a, H2b | total drop of 3-hop at level 20, QA2 and QA3 | at least 5 points | dilution, similar sentences, larger ages | prediction |
| H3 | age part of 3-hop at level 20: QA1 − QA2 | at least 10 points | 63% of QA1 sentences get an unseen age, 1% in QA2 | prediction |
| H4a, H4b, H4c | 3-hop `D20`: random-age − standard training, QA1, QA2, QA3 | at least 5 points | the model learns to use large ages | QA1 confirmation, others prediction |
| H5 | total drop at level 20 on QA2: 2-hop − 3-hop | at least 5 points | proposal: more hops reduce sensitivity to distractors | prediction, secondary condition |

Everything else (levels 5 and 10, 1-hop, Bag-of-Words, other differences) is **exploratory**: described, without a claim of confirmation.

### Statistical criteria
For each comparison, the difference is computed **inside each seed**, then averaged over the 5 seeds.
- **Seed interval:** 95% Student interval over the 5 differences (4 degrees of freedom). It covers the variation of training.
- **Story interval:** 95% percentile bootstrap over **stories**, 10,000 draws, seed 0, averaged over the 5 seeds. Questions of one story are not independent, so whole stories are drawn. It covers the variation of test stories.

| Verdict | Condition |
|---|---|
| **Supported** | mean at least the predicted size, **and** same direction in all 5 seeds, **and** both intervals exclude 0; for the 9 secondary tests, also a Holm-corrected paired t-test below 0.05 |
| **Not supported** | the upper limit of the seed interval is below the predicted size |
| **Inconclusive** | every other case |

- The primary comparison has one test at 5%, without correction.
- All 5 seeds count, including runs marked *not converged*. A second table without these runs is given only as a sensitivity check; it never changes a verdict.
- If a seed failed (`nan`), the comparison uses the seeds that exist and the verdict is at most *inconclusive*.
- If the mean clean accuracy of 3-hop on QA2 is below 80%, P and H5 are reported as **not interpretable**.
- The same distractor draw is used everywhere, so no interval covers the variation of the distractors themselves.
- Five seeds are few: the t-test assumes nearly normal differences and has little power. The individual values are always shown.

## Dataset and leakage prevention
- Tasks: English QA1, QA2 and QA3, version `en-10k`. File and checksum: `data/DATA_MANIFEST.yml`.
- Per task: 1,800 training stories (9,000 questions), 200 validation stories (1,000 questions), split by story with seed 42, and the official test files.
- The test set is never used for model selection. It is opened **once**, after the freeze.
- Each question sees only the **preceding** story sentences. Keep source story, split, answer and supporting IDs.
- Vocabulary and labels come from training data only, with an `<unk>` word.
- Supporting IDs are diagnostic metadata, **never** model inputs.

## Models
| | Bag-of-Words | 1-hop MemN2N | 3-hop MemN2N |
|---|---|---|---|
| Embedding size | 32 | 32 | 32 |
| Memory reads | 0 | **1** | **3** |
| Temporal encoding | no | yes, 70 ages | yes, 70 ages |
| `H` matrix, `u = H u + o` | no | yes | yes, the same for all hops |
| Output | whole vocabulary, no bias | same | same |
| Starting weights | N(0, 0.1), `<pad>` at zero | same | same |
| Parameters QA1 / QA2 / QA3 | 2,016 / 3,360 / 3,456 | 8,192 / 9,984 / 10,112 | 8,192 / 9,984 / 10,112 |

- The MemN2N models (also 2-hop, see below) share `A`, `B`, `C`, `T_A`, `T_C`, `H` and `W` between hops. **Only the number of reads differs.**
- Sentences are sums of word vectors. Position encoding, linear start and the paper's 10% random noise are **not** used, so this is not a full reproduction of the paper's best model.
- Bag-of-Words: one embedding table, masked mean of the story words and of the question words, joined, one linear layer.

## Training hyperparameters
Identical for all models, tasks, seeds and training conditions.

| Setting | Value |
|---|---|
| Optimizer | SGD, no momentum, no weight decay |
| Learning rate | 0.01 for epochs 1–25, 0.005 for epochs 26–50, 0.0025 for epochs 51–60 |
| Epochs | 60, no early stopping |
| Batch size | 32, shuffled at each epoch with the training seed |
| Loss | cross-entropy on logits, **summed** over the batch |
| Gradient limit | total norm of all weights at most 40 |
| Seeds | 42, 43, 44, 45, 46 |
| Random generators | starting weights and batch order: training seed; random ages: a **separate** generator, training seed + 1000 |
| Restarts | none |

The recipe was chosen with other seeds (1–6 and 11–14). Seeds 42–44 were used before, in the labs and in the age-shift study, but never with this recipe.

Two differences from the paper: it trains up to 100 epochs, and it limits the gradient of each matrix separately.

## Training conditions
| Condition | Role | Models |
|---|---|---|
| **Standard clean training** | **Reference.** All main conclusions about hops and distractors come from it | Bag-of-Words, 1-hop, 3-hop; 2-hop on QA2 |
| **Random empty ages** | **Separate robustness intervention.** Clean stories, with 0 to 20 empty ages placed at random between sentences | 1-hop, 3-hop; 2-hop on QA2 |

- Never pool the two conditions, and never replace the reference by the intervention.
- For each training question at each epoch, the number of empty ages is drawn uniformly from 0 to 20, and each one is placed uniformly between sentences (`random_empty_ages()` in `train.py`).
- The intervention adds no sentence. Bag-of-Words has no ages, so it does not apply to it.
- Total: 3 tasks × 5 seeds × (3 standard + 2 random-age) = 75 runs, plus 2-hop on QA2: 2 conditions × 5 seeds = 10 runs. **85 training runs.**

### Secondary condition: 2-hop on QA2 (ADR-017)
- Same parameters and recipe as 1-hop and 3-hop; only the number of reads is 2. QA2 only.
- Reason: 1-hop does not learn clean QA2, so 1-hop vs. 3-hop cannot compare robustness there. 2-hop vs. 3-hop can, if both learn.
- Always call it secondary. It was added **before** any final run, after a development check on clean validation data.

## Evaluation conditions
| Condition | Sentences added | Ages changed |
|---|---|---|
| Clean (level 0) | no | no |
| Age-shift control (5, 10, 20) | no | yes, as in the longer story |
| Distractors (5, 10, 20) | yes | yes |

- Every distractor result is reported next to its age-shift control. The gap between them estimates the effect of the added content. The two effects may interact, so do not present them as an exact sum.
- Bag-of-Words has no age-shift condition: its result cannot change.
- **The control must use exactly the ages of the original facts in the matching distractor story**: same question, same level, same distractor seed, after the memory limit. `check_age_control()` in `evaluate.py` compares them by sentence ID and stops the run at the first difference. It must pass for every question and level before any accuracy is computed.
- Development check, all eligible validation questions, 4 levels: 231,544 sentence ages, all identical to the ages the model computes for the distractor story.

## Distractors
- Exactly 0, 5, 10 or 20 added sentences, nested levels, distractor seed 42, the same sentences for all models and training seeds.
- Movement sentences about unrelated people only, with words from the training vocabulary. Original sentences, order, question, answer and supporting facts are unchanged.
- Validity is checked with the rule-based reader (`src/memn2n/world.py`): same answer, no contradiction.
- Harder distractors, such as related people, are a separate experiment.

## Eligible questions, coverage and selection bias
- A question with no unrelated person is removed from **every** level, **including level 0**, for **all** models and both training conditions.

| Task | Validation coverage | Test coverage |
|---|---|---|
| QA1 | 1,000 / 1,000 (100%) | measured in Lab 09, after the freeze |
| QA2 | 1,000 / 1,000 (100%) | measured in Lab 09, after the freeze |
| QA3 | 965 / 1,000 (96.5%) | measured in Lab 09, after the freeze |

- **The removal is not random.** The 35 removed QA3 questions come from much longer stories: 118 sentences on average, against 49. Coverage is 100% up to 25 sentences, 99% for 26–50, 97% for 51–100 and 75% above 100.
- Consequence: QA3 results under-represent very long stories. Comparisons between levels, models and training conditions use the same questions, so they stay paired.
- Always report coverage next to QA3 results, and clean accuracy both on eligible questions and on all questions.

## Memory and QA3 truncation
- Keep the 50 most recent clean sentences, then add the `N` distractors among them: at most 70 slots. Bag-of-Words reads exactly the same sentences.
- **41.5% of QA3 stories have more than 50 sentences and lose their oldest ones** (3,731 of 9,000 training and 415 of 1,000 validation questions). In QA2 it is 10 of 9,000 and 3 of 1,000; in QA1, none.
- The same sentences are lost at every level, including level 0, in training and in evaluation.
- No supporting fact is lost in training or validation data. The rule-based reader still answers all cut validation questions, and all but 11 of the cut QA3 training questions.
- Before any evaluation, check that no supporting fact, no distractor and none of the 50 kept sentences is lost. If the test set fails this check, stop and report it; do not adjust the limit after seeing test results.

## Checkpoint selection
1. After each of the 60 epochs, compute the loss on the **clean validation questions** (all 1,000), with **normal ages**, in both training conditions.
2. Keep the epoch with the lowest loss. If two are equal, keep the earliest.
3. Evaluate only this checkpoint, at every level and for the age-shift control.
4. Distractor, control and test results **never** influence the choice of the epoch, the seed or any setting.
5. Save with each checkpoint: task, model, training condition, seed, epoch, clean validation loss and accuracy, vocabulary, settings and code commit.

## Seeds and failed runs
- 5 seeds, no restarts, no selection between seeds, no replacement.
- **Every run appears in the results**, with its own line. Means and standard deviations use all runs that finished, and state how many.
- A run whose selected checkpoint has a clean **training** accuracy below 60% is marked *not converged*. The mark is a description: the run stays in the tables and in the means. If some seeds of a model converge and others do not, also show the individual values, because the mean then describes neither group.
- A run with a `nan` or infinite loss is reported as failed, with the reason, and is never repeated.
- **Interruption** (power cut, closed computer, error of the machine): the run continues from its last complete epoch, with the same weights, optimizer and random generators. The result is identical to a run without interruption. A resumed run is refused if the settings, the code or the PyTorch version changed.
- A model that fails on clean stories cannot show a meaningful loss with distractors. Say so instead of calling it robust. In development, 1-hop and Bag-of-Words did not learn QA2 and QA3, so this case is expected.

## Evaluation
- Exact-match answer accuracy by task, model, training condition and level. Mean, standard deviation and each seed.
- Accuracy drop from level 0 on the same questions, compared with the baseline.
- Record configuration, seed, code commit, input digest, epochs and hardware for each run.
- Inspect successes, failures and attention maps; attention weights **do not prove** a logical reasoning chain.

## Material kept for the paper
Kept for each final run, for Labs 10 to 12:

| Material | Place |
|---|---|
| Selected weights, last weights, training history, settings digest, commits | `outputs/checkpoints/lab09_final/` |
| Predictions, probability of the correct answer, and attention of **every** question, condition and level | `outputs/predictions/lab09_final/` |
| Evaluated questions with their distractors, IDs and supporting facts | `data/distractors/*_test_seed42.json` |
| Log of each run and of each launch, with machine and package versions | `outputs/logs/lab09_final/` |
| Metrics, training histories, hypothesis table and figures (in Git) | `experiments/lab09/` |

Never delete or overwrite; add new files instead.

| Material | Place |
|---|---|
| Age-shift study and convergence study: scripts, data, figure, draft caption | `experiments/diagnostics/` |
| Conceptual figures and their script | `reports/figures/` |
| Lab 07 and Lab 08 diagnostic figures and tables (copies of the local outputs) | `experiments/diagnostics/lab07/`, `lab08/` |

Diagnostic results use other settings than Lab 09 and validation data only. Never mix them with final results in one table.

## Freeze checklist
- [x] Distractor strategy, memory rule, eligible questions, training conditions and age-shift control approved.
- [x] QA2 and QA3 convergence solved on clean validation data (3-hop; see the study in `DECISIONS.md`).
- [x] Hyperparameters, `H`, seeds, dataset version and architecture approved (ADR-012 to ADR-016).
- [x] Configuration files updated.
- [x] Lab 08 completed.
- [x] Generator and `shifted_ages` moved to `src/memn2n/distractors.py`, with tests.
- [x] Age-shift diagnostic rerun with this code: identical to the saved results.
- [x] Generation stops with an error instead of looping; `shifted_ages` aligned with the encoded memory, also for cut QA2 and QA3 stories.
- [x] Lab 09 exercises completed and checked with development seeds (1, 2) on validation data.
- [x] Final runner ready and tested: `src/memn2n/experiment.py` and `experiments/lab09/run.py`. Skips completed runs, resumes from the last complete epoch.
- [x] Lab 09 notebook compared with the final runner: exactly the same weights on 2 development runs (3 epochs).
- [x] Full development runs (60 epochs, seed 1, clean validation) agree with the convergence study: QA1 1-hop 1.000, QA2 3-hop 0.991, QA2 2-hop random ages 0.999, QA3 3-hop 0.956.
- [x] Complete rehearsal on all tasks (34 runs, 2 epochs): train, evaluate, analyze. Its QA2 and QA3 distractor scores were not looked at.
- [x] 2-hop on QA2 and separate random generators approved (ADR-017, ADR-018).
- [x] Resource use measured; launch approved by the team if resources are sufficient.
- [x] Hypotheses and primary comparison written in the section above.
- [x] Rule for the interpretation of 5 seeds written: which difference counts as a result.
- [x] All work committed, so that the freeze can name a commit.
- [x] Protocol frozen on 2026-12-26 at commit `66c95f6`, `status: frozen` in `experiment_grid.yaml`.

`freeze_problems()` in `src/memn2n/protocol.py` reads this list. While one line is open, final seeds (42 to 46) and `load_test_examples()` are refused. Only after the freeze may the test set be opened.

### Order of the final work, after the freeze
1. Train the 85 runs with `experiments/lab09/run.py train`. Training and validation data only.
2. Check that all 85 runs are there, and list the ones that failed or did not converge.
3. Open the test set once: measure coverage, run the integrity checks (answers, contradictions, memory, ages).
4. Only if every check passes, evaluate the 85 checkpoints in one pass, and save every line.

## Changes after the freeze
None.

## Study limitations
bAbI is synthetic. Results should not be generalized to real-world language understanding without additional evaluation. The settings were chosen on validation data. Distractors are simple and mention only unrelated people.
