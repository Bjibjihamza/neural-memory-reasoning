# Research progress log

## 2026-10-29 — Proposal approved; workstation design approved

**Goal:** Establish a reliable starting environment before writing the neural model.  
**Work:** Designed project layout, documentation, dependencies, source skeleton and tests.  
**Evidence:** `README.md`, `docs/`, `src/`, `tests/`, `proposal/`.  
**Decision:** Keep all research documentation versioned in the repository; raw data/models remain local.  
**Open questions:** Verify bAbI download and GPU support on the team machines.  
**Next:** Both teammates bootstrap environment, then begin Lab 01.

## 2026-12-26 — Lab 06 prepared: real data and training notebook

**Goal:** Prepare everything needed to train MemN2N, without solving the training exercises.  
**Changes:** Real bAbI pipeline (`data.py`), Lab 05 model with optional temporal encoding (`model.py`), notebook `06_training_pipeline.ipynb` with 23 empty exercises, new tests, stale proposal path fixed in `test_config.py`.  
**Evidence:** Tests and notebook setup cells run in Python 3.12. The exercises were solved once in a temporary copy, not kept in the repository, to check that they are feasible.  
**Finding:** On QA1 validation, one seed, the pipeline learns with temporal encoding and stays near 65% without it. On QA2, the current model stays near 38%. These are development checks on validation data, **not experimental results**.  
**Next:** Complete Lab 06 and decide P-01 to P-06 in `DECISIONS.md`.

## 2026-12-26 — Lab 06 completed

**Goal:** Train MemN2N on real QA1 data.  
**Changes:** All 23 exercises of `06_training_pipeline.ipynb` solved and run.  
**Evidence:** Notebook outputs; checkpoint `outputs/checkpoints/lab06_qa1_1hop.pt` (local only).  
**Finding:** 1-hop and 3-hop models both reach 100% QA1 validation accuracy (seed 42, 10 epochs). This is a pipeline check, not a research result.  
**Next:** Decide P-01 to P-06, then Lab 07.

## 2026-12-26 — Lab 07 prepared: baseline and clean evaluation

**Goal:** Prepare the comparison of Bag-of-Words, 1-hop and 3-hop on clean stories, without solving the exercises.  
**Changes:** Notebook `07_baseline_evaluation.ipynb` (20 code exercises, 3 written answers), `train.py`, `evaluate.py`, `figures.py`, opt-in `H` in `model.py`, two conceptual figures in `reports/figures/conceptual/`, new tests.  
**Evidence:** Tests pass; provided cells run; a solved temporary copy runs from start to end. The test set was not used.  
**Finding:** Correction to P-06: `H` lets 3 hops learn QA2 and QA3, but not reliably. One of three QA2 seeds stayed stuck with a memory of 50. Development checks, **not experimental results**.  
**Next:** Complete Lab 07 and decide P-01 to P-07 in `DECISIONS.md`.

## 2026-12-26 — Lab 07 completed

**Goal:** Compare Bag-of-Words, 1-hop and 3-hop on clean stories.  
**Changes:** All exercises of `07_baseline_evaluation.ipynb` solved and run.  
**Evidence:** Notebook outputs; `outputs/metrics/lab07_validation_seed42.csv` and `outputs/figures/fig07_*` (local only).  
**Finding (diagnostic: validation data, seed 42, 30 epochs, learning rate 0.001, no `H`):**

| Task | Bag-of-Words | 1-hop | 3-hop |
|---|---|---|---|
| QA1 | 0.406 | 1.000 | 1.000 |
| QA2 | 0.326 | 0.395 | 0.391 |
| QA3 | 0.330 | 0.422 | 0.389 |

Neither MemN2N model learns QA2 or QA3 with these settings, so the hop comparison is undecided.  
**Next:** Decide P-01 to P-07, rerun the comparison, then Lab 08.

## 2026-12-26 — Lab 08 prepared: distractor generation

**Goal:** Prepare safe, reproducible distractors for QA1–QA3, without solving the exercises.  
**Changes:** Notebook `08_distractor_generation.ipynb` (19 code exercises, 3 written answers), `world.py` (rule-based reader), optional `ages` argument in `MemN2N.forward` for diagnostics, `LEVEL_COLORS`, two conceptual figures, new tests.  
**Evidence:** The rule-based reader answers all 30,000 training and validation questions correctly. In a solved temporary copy, all 11,860 generated validation examples keep their answer, with no contradiction, unknown word or lost fact. The test set was not used.  
**Finding:** On QA1, most of the accuracy drop comes from sentence ages never seen in training, not from the distractors (P-05). Diagnostic, **not an experimental result**.  
**Next:** Complete Lab 08 and decide P-01 to P-09 before Lab 09.

## 2026-12-26 — Decisions approved, convergence solved on clean data

**Goal:** Record the approvals and solve QA2/QA3 convergence before Lab 09.  
**Changes:** ADR-007 to ADR-011; protocol rewritten as a draft with a freeze checklist; `experiments/diagnostics/` with data, scripts and figure; `random_empty_ages()` in `train.py`.  
**Evidence:** 132 clean development runs in `results/convergence.csv`; age-shift study with 3 seeds in `results/age_shift_qa1.csv`.  
**Finding:** With `H` and the paper's SGD recipe, 3 hops learn QA2 and QA3 in 10 of 10 runs each. The age-shift result on QA1 holds with 3 seeds. Validation data only, **not final results**.  
**Next:** Approve P-01 to P-04, P-06, P-07 and P-10, solve Lab 08, then freeze the protocol.

## 2026-12-26 — Lab 09 settings approved, protocol not frozen

**Goal:** Write the approved settings everywhere, without starting Lab 09.  
**Changes:** ADR-012 to ADR-016; configs, protocol, data manifest and proposal (dataset version) updated; `check_age_control()` added.  
**Evidence:** The control ages are identical to the ages in the distractor stories for all 231,544 sentence ages checked. The age-shift diagnostic gives the same numbers with the check on.  
**Next:** Complete Lab 08, move the generator to `src/`, then freeze the protocol.

## 2026-12-26 — Lab 08 completed

**Goal:** Generate and check the distractors.  
**Changes:** All exercises of `08_distractor_generation.ipynb` solved; generator and age control moved to `src/memn2n/distractors.py` with tests.  
**Evidence:** 1,000 / 1,000 / 965 eligible validation questions, 0 failures in all checks. The 3-seed age-shift diagnostic, rerun with this code, is identical to the saved results. The test set was not used.  
**Next:** Write the Lab 09 hypotheses, then freeze the protocol.

## 2026-12-26 — Lab 08 review, Lab 09 prepared

**Goal:** Make the Lab 08 functions safe for all tasks and prepare Lab 09, without freezing.  
**Changes:** `shifted_ages()` applies the memory limit itself and refuses misaligned memory; `add_distractors()` stops with an error after 10,000 failed draws for one distractor; `BagOfWords` moved to `model.py`; `protocol.py` refuses final seeds and the test set before the freeze; `09_controlled_experiments.ipynb` created with 12 empty code exercises and 4 written answers.  
**Evidence:** Regenerated distractors equal the Lab 08 files for all tasks. The age diagnostic is identical to the saved results. A temporary solved copy of Lab 09 runs from start to end on QA1, and one-epoch checks run on QA2 and QA3.  
**Development check:** 2-hop on clean validation data, 3 seeds: QA2 0.99 each; QA3 0.85, 0.86, 0.39 (P-11).  
**Next:** Lab 09 exercises, hypotheses, P-11 and P-12 (both approved in the next entry).

## 2026-12-26 — 85-run design and final runner

**Goal:** Add 2-hop on QA2, and prepare a runner that can stop and continue. Nothing final launched.  
**Changes:** ADR-017 and ADR-018; `two_hops.yaml`; `experiment.py`, `experiments/lab09/run.py` and tests; Lab 09 updated (13 empty code exercises, 4 written answers).  
**Evidence:** A development launch killed by force, then continued, gives exactly the same weights and history as a launch without interruption (10 QA1 runs, 3 epochs). Benchmark: about 2.7 hours for the 85 runs, one at a time.  
**Next:** Lab 09 exercises and hypotheses, then the freeze.

## 2026-12-26 — Lab 09 solved, hypotheses written

**Goal:** Finish Lab 09 and validate the pipeline before the freeze.  
**Changes:** 13 exercises and 4 answers; hypotheses and statistical criteria in the protocol; `analyze.py` written before any result; the runner keeps predictions, attention, logs and metadata.  
**Evidence:** Notebook and runner give the same weights; four full development runs agree with the convergence study; the rehearsal of 34 runs works.  
**Problem found:** NumPy (conda) and PyTorch (pip) each load an OpenMP library, and a script can crash if PyTorch starts first. scikit-learn hides this. Training is not affected: the weights are equal with and without scikit-learn. `analyze.py` starts NumPy first.  
**Next:** Freeze, then the 85 final runs.

## 2026-12-27 — Final experiment finished

**Goal:** Train the 85 runs, open the test set once, apply the frozen analysis.  
**Changes:** `RESULTS.md`, result tables and figures in `experiments/lab09/`. No change of method, code or settings.  
**Evidence:** Protocol frozen at `66c95f6`, runs trained at `a1bee59` in 1 h 54 min. 85 completed, 0 failed. All 620 accuracies recomputed from the saved predictions: 0 differences.  
**Finding:** The primary hypothesis is supported, narrowly (content costs 3-hop 5.4 points on QA2). 7 of the 9 secondary hypotheses are supported, H3 is not supported, H5 is inconclusive. Unexpected: changed sentence ages cost 23.3 points on QA2, although we expected little.  
**Next:** Lab 10.

## 2026-12-27 — Backup, and Lab 10 prepared

**Goal:** Protect the outputs, and prepare the analysis of the unexpected QA2 result.  
**Changes:** Backup archive with checksums (490 files, 171 MB); `10_attention_error_analysis.ipynb` with 13 empty code exercises and 2 written answers; pilot in `experiments/lab10/`.  
**Evidence:** A temporary solved copy runs on validation data. Nothing was trained, and the Lab 09 files are unchanged. The new test-set check (exercise 8.1) was not run.  
**Finding:** Exploratory, validation data: see `experiments/lab10/README.md` (it contains the solution).  
**Next:** Complete Lab 10.

## 2026-12-27 — Lab 10 finished

**Goal:** Explain why changed ages cost so much on QA2. Exploratory, no training.  
**Changes:** Lab 10 notebook solved with written interpretations; 10 tables, 4 post-hoc test tables and 9 figures in `experiments/lab10/results/`.  
**Evidence:** Seven claims about the test questions were committed (`8e702a4`) before the check, which was run once. All seven held. Lab 09 scores are reproduced exactly and its files are unchanged.  
**Finding:** The age of the supporting fact about the object matters, not the age of sentences in general. Part of the loss stays unexplained, and QA3 is less clear.  
**Next:** Lab 11.

## 2026-12-27 — Lab 11 prepared

**Goal:** Prepare the statistical analysis of the final results.  
**Changes:** `11_results_analysis.ipynb` with 11 empty code exercises and 3 written answers; plan in `experiments/lab11/README.md`.  
**Evidence:** A temporary solved copy recomputes all 620 accuracies and the ten frozen verdicts independently, with the same results. Lab 09 files are unchanged.  
**Next:** Complete Lab 11, then the report.

## 2026-12-27 — Lab 11 finished

**Goal:** Final statistics, without changing any verdict.  
**Changes:** Lab 11 notebook solved; tables (CSV, LaTeX) and 2 figures in `experiments/lab11/results/`.  
**Evidence:** All 620 accuracies and the ten verdicts are recomputed independently, with the same values. Lab 09 files are unchanged.  
**Finding:** The primary result is supported but fragile: without seed 44, 45 or 46, its interval includes 0. More seeds are the first need of a future study.  
**Next:** Inventory for the paper, then its structure, decided together.

## 2026-12-27 — Lab 12.8 and 12.9: follow-up experiments and their integration

**Goal:** Test the main objections of the audit, then revise the paper.  
**Changes:** 15 runs with the original noise, 20 new distractor draws and random questions, with rules frozen in `f205c18`; results in `experiments/lab12_followup/`. The paper has a new Section 9 and revised claims everywhere.  
**Evidence:** Follow-up numbers computed twice from the raw predictions. The Lab 09 files and the ten verdicts are unchanged.  
**Finding:** With the original noise, the age contrast is smaller but persists (QA2: 23.3 to 15.8 points); QA3 is inconclusive. P holds in 16 of 20 draws, the minimum. Clean accuracy overstates what the models can do.  
**Next:** Review by both authors, then the Zenodo package.

## 2026-12-27 — Lab 12.10: reproducibility package

**Goal:** Let a reader check the paper without us. Nothing published.  
**Changes:** `artifact/` (build, verification and privacy scripts, environment, third-party notices), second computation of the remaining statistics, dated corrigendum of the follow-up protocol.  
**Evidence:** `artifact/VERIFICATION_REPORT.md`. No new training.  
**Next:** Review, licenses by both authors, then Lab 12.11.

## 2026-12-27 — Lab 12.11: editorial review

**Goal:** A clearer and shorter manuscript.  
**Changes:** Main text from 28 to 25 pages; details moved to the appendices; drafts of the statements. Report: `docs/EDITORIAL_REPORT.md`.  
**Evidence:** All numbers checked again; no result changed.  
**Next:** Approval, then Lab 12.12.

---

## Template for future sessions

### YYYY-MM-DD — short task title
**Goal:**  
**Changes:**  
**Evidence (commit/config/run):**  
**Finding / blocker:**  
**Next action:**
