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

---

## Template for future sessions

### YYYY-MM-DD — short task title
**Goal:**  
**Changes:**  
**Evidence (commit/config/run):**  
**Finding / blocker:**  
**Next action:**
