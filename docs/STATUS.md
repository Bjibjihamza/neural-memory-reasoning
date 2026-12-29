# Status — single source of truth

**Last updated:** 2026-12-29  
**Phase:** article published; course report remaining  
**Status:** Labs 01–11 covered. Lab 12: draft, audit, [follow-up experiments](../experiments/lab12_followup/RESULTS.md) and their integration are done; the research article and its supplement (`reports/article/`) and the reproducibility package are published on Zenodo. Lab 13: the [Explorer](https://memnet.bjibjihamza.tech) is online. **Remaining: Lab 14, the CS 351 academic report.** The final experiment is finished: [results](../experiments/lab09/RESULTS.md). Exploratory analysis: [Lab 10](../experiments/lab10/README.md).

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
- [x] Lab 09: hypotheses written, protocol frozen, 85 runs completed, test set evaluated once.
- [x] Lab 10: exploratory analysis of changed ages, with a post-hoc check on the test questions.
- [x] Lab 11: final statistics, tables and figures. The ten verdicts are recomputed; the primary result is supported but fragile.

## Now / next
- [x] Story of the paper decided, title unchanged ([inventory](PAPER_INVENTORY.md)).
- [x] [Paper plan](PAPER_PLAN.md) approved: outline, pages, figures, tables.
- [x] [Literature review](../research/LITERATURE_REVIEW.md) and scientific positioning approved.
- [x] Visual identity approved: [design system](../reports/paper/figures/DESIGN_SYSTEM.md) and three pilot figures.
- [x] Final figures approved: 12 for the main text, 8 for the appendix ([inventory](../reports/paper/figures/FIGURES.md)).
- [x] LaTeX foundation of the paper, approved.
- [x] Lab 12.6: complete draft of the paper, in approved batches ([plan](PAPER_PLAN.md), Section 6).
- [x] Lab 12.7: [audit](PAPER_AUDIT.md). Lab 12.8: corrections and three follow-up experiments ([protocol](FOLLOWUP_PROTOCOL.md), [results](../experiments/lab12_followup/RESULTS.md)).
- [x] Lab 12.9: follow-up results integrated in the paper, approved.
- [x] Lab 12.10: reproducibility package ([report](../artifact/VERIFICATION_REPORT.md)), approved. Published with Lab 12.12D.
- [x] Lab 12.11: shorter manuscript and editorial review ([report](EDITORIAL_REPORT.md)), provisionally approved.
- [x] Lab 12.12A: preparation of the publication; instructions for an optional [check on another computer](VERIFY_ON_ANOTHER_COMPUTER.md).
- [x] Lab 12.12B and C: publication decisions; research article in two layouts with a separate supplement, reviewed and approved by the author on 2026-12-28.
- [x] Lab 12.12D: published on Zenodo on 2026-12-28, version 1.0: article [10.5281/zenodo.25701679](https://doi.org/10.5281/zenodo.25701679), package [10.5281/zenodo.25701730](https://doi.org/10.5281/zenodo.25701730).
- [x] Lab 13: Interactive Research Explorer, online at https://memnet.bjibjihamza.tech ([code](https://github.com/Bjibjihamza/neural-memory-explorer), version 1.0.0).
- [ ] **Remaining: Lab 14, CS 351 academic report.** Not started.

## Outstanding issues
- **The test set is open.** Every new analysis of it is exploratory. The frozen method and the verdicts do not change.
- Checkpoints, predictions and attention weights are not in Git. They are published in the Zenodo package. A verified backup of the Lab 09 runs is on drive D of Hamza's computer (`lab09-final-backup-2026-12-27.zip`, SHA-256 `e27f271f…fe1123`). This backup has no copy outside this computer.
- **1-hop fails on clean QA2 and QA3 (about 40%)**, so it cannot be compared with 3-hop for robustness there. 2-hop is added on QA2 only (ADR-017); on QA3 the question stays open.
- **QA2 and QA3 are not learned with the settings used in the labs.** On clean validation data, `H` with the paper's SGD recipe solves this for 3 hops (10 of 10 runs on each task). These settings are approved for Lab 09 (ADR-013, ADR-014, ADR-016).
- The default `python` on Hamza's machine is 3.13, which the project does not support. Use the conda environment `cenv` (3.12). It has a CPU-only PyTorch and no `pytest`.
- **Distractors also change sentence ages.** On QA1, this alone causes most of the accuracy drop. The control and the separate random-age training are approved (ADR-010, ADR-011).

## Updating this file
Keep this page short: current milestone, completed items, immediate next actions, blocker. Link a detailed entry in `PROGRESS_LOG.md` after each session.
