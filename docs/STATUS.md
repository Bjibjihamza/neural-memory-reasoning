# Status — single source of truth

**Last updated:** 2026-12-26  
**Phase:** 2 — MemN2N implementation  
**Status:** Labs 01–08 covered. Lab 09 is prepared, exercises not solved. Scores so far are diagnostic. **No scientific experiment has been run yet.**

## Completed
- [x] Proposal approved; paper notes written; GitHub repository connected.
- [x] Lab 01 on real bAbI data. Labs 02–05 on toy data, up to the 1-hop / 3-hop `MemN2N` class.
- [x] Real bAbI pipeline in `src/memn2n/data.py`: story-level split, training-only vocabulary, `<unk>`, padding, tensors.
- [x] Reusable model in `src/memn2n/model.py`: the Lab 05 model plus optional temporal encoding.
- [x] Lab 06: training and validation loops, curves, checkpoints and seeds, on QA1 validation data.
- [x] Lab 06 loops moved to `train.py` and `evaluate.py`; shared figure style in `figures.py`; optional `H` matrix in `model.py`, off by default.
- [x] Lab 07: Bag-of-Words baseline, and 3 models × 3 tasks on clean validation data (one seed, diagnostic).
- [x] Rule-based story reader in `world.py`, used to check that distractors never change an answer.
- [x] All Lab 09 settings approved (ADR-007 to ADR-016) and written in `configs/`.
- [x] Lab 08: distractors for QA1–QA3 validation stories; generator in `distractors.py`, tested on all of them.

## Now / next
- [ ] Finish the freeze checklist of the [protocol](EXPERIMENT_PROTOCOL.md). Nothing is frozen yet; `freeze_problems()` lists what is missing.
- [ ] Complete `notebooks/09_controlled_experiments.ipynb` (development seeds only) and write the hypotheses **before** any final run.
- [ ] Approve the launch time of the 85 final runs (`experiments/lab09/README.md`).

## Outstanding issues
- **1-hop fails on clean QA2 and QA3 (about 40%)**, so it cannot be compared with 3-hop for robustness there. 2-hop is added on QA2 only (ADR-017); on QA3 the question stays open.
- **QA2 and QA3 are not learned with the settings used in the labs.** On clean validation data, `H` with the paper's SGD recipe solves this for 3 hops (10 of 10 runs on each task). These settings are approved for Lab 09 (ADR-013, ADR-014, ADR-016).
- The default `python` on Hamza's machine is 3.13, which the project does not support. Use the conda environment `cenv` (3.12). It has a CPU-only PyTorch and no `pytest`.
- **Distractors also change sentence ages.** On QA1, this alone causes most of the accuracy drop. The control and the separate random-age training are approved (ADR-010, ADR-011).

## Updating this file
Keep this page short: current milestone, completed items, immediate next actions, blocker. Link a detailed entry in `PROGRESS_LOG.md` after each session.
