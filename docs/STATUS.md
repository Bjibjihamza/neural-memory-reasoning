# Status — single source of truth

**Last updated:** 2026-12-26  
**Phase:** 2 — MemN2N implementation  
**Status:** Labs 01–07 covered, with diagnostic scores from one seed. **No scientific experiment has been run yet.**

## Completed
- [x] Proposal approved; paper notes written; GitHub repository connected.
- [x] Lab 01 on real bAbI data. Labs 02–05 on toy data, up to the 1-hop / 3-hop `MemN2N` class.
- [x] Real bAbI pipeline in `src/memn2n/data.py`: story-level split, training-only vocabulary, `<unk>`, padding, tensors.
- [x] Reusable model in `src/memn2n/model.py`: the Lab 05 model plus optional temporal encoding.
- [x] Lab 06: training and validation loops, curves, checkpoints and seeds, on QA1 validation data.
- [x] Lab 06 loops moved to `train.py` and `evaluate.py`; shared figure style in `figures.py`; optional `H` matrix in `model.py`, off by default.
- [x] Lab 07: Bag-of-Words baseline, and 3 models × 3 tasks on clean validation data (one seed, diagnostic).

## Now / next
- [ ] Decide the open points P-01 to P-07 in [DECISIONS.md](DECISIONS.md), then rerun Challenge 6 of Lab 07.
- [ ] Lab 08: distractor generation.

## Outstanding issues
- **QA2 and QA3 are not learned with the current default model.** With the `H` matrix, 3 hops can learn them, but not with every seed. See P-06 in [DECISIONS.md](DECISIONS.md).
- `en-valid-10k` (proposal, configs) is not in our archive; the labs use `en-10k` (P-01).
- The default `python` on Hamza's machine is 3.13, which the project does not support. Use the conda environment `cenv` (3.12). It has a CPU-only PyTorch and no `pytest`.
- `distractors.py` is still a placeholder (Lab 08).

## Updating this file
Keep this page short: current milestone, completed items, immediate next actions, blocker. Link a detailed entry in `PROGRESS_LOG.md` after each session.
