# Lab 09 — Final runs

**Finished on 2026-12-27: 85 runs completed, test set evaluated once. Results: [RESULTS.md](RESULTS.md).** The runs are listed by `configs/experiment_grid.yaml` and trained by `src/memn2n/experiment.py`.

Run from the project folder, with the `cenv` environment.

| Command | What it does |
|---|---|
| `python experiments/lab09/run.py status` | Completed, interrupted, failed and waiting runs. Trains nothing |
| `python experiments/lab09/run.py benchmark` | 2 epochs of each kind of run with development seed 1. About 2 minutes, one thread |
| `python experiments/lab09/run.py train --dev --task QA1 --epochs 3` | Small development test, seeds 1 and 2, separate folder |
| `python experiments/lab09/run.py train --jobs 2` | **Final runs.** Refused before the freeze, or if the code is not committed |
| `python experiments/lab09/run.py evaluate --split test` | **Opens the test set, once.** Refused before the freeze, or if one run is missing |

## Stop and continue
- Stop with Ctrl+C at any time. The **same command** continues.
- Completed runs are skipped. An interrupted run continues after its last complete epoch, so at most one epoch per run is lost.
- A resumed run gives exactly the same weights as a run without interruption. This is tested, also with a program killed by force.
- If the settings, the code or the PyTorch version changed, the runner refuses to continue. It never mixes two versions.
- A run with a `nan` or infinite loss is reported as failed and never repeated.
- Two launchers cannot use the same folder.

Checkpoints go to `outputs/checkpoints/lab09_final/` (not in Git). Results go to this folder and are never overwritten.

## Resources
Measured on 2026-12-26 with 2 epochs per kind of run, one thread, low priority, while the computer was about 75% busy (i5-10300H, 4 cores).

| | One run at a time |
|---|---|
| Processor | 1 of 8 threads |
| Memory | about 0.6 GB per process, plus a small launcher |
| Graphics card | not used |
| Disk | less than 0.1 GB |
| 85 runs | **about 2.7 hours**; plan 2.5 to 4 hours |

The real launch took 1 h 54 min with 2 runs at a time.

Two epochs are a small sample, and other programs change the speed. Run the benchmark again just before the launch. More jobs help only if cores are free: one more job needs one free core and about 0.6 GB.
