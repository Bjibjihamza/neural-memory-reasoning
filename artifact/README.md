# Reproducibility package

Data, models and checks of *When Does Neural Memory Fail? Investigating Distractors in Multi-Hop Reasoning* by Hamza Bjibji (ENSA Tétouan, Abdelmalek Essaâdi University, Morocco). The work began as a group project for the course CS 351.

**License:** MIT for the original code, CC BY 4.0 for the original models, predictions, figures and texts. Third-party material keeps its own license. Details: `LICENSES.md` and `THIRD_PARTY.md`.

**DOI of this package:** [10.5281/zenodo.25701730](https://doi.org/10.5281/zenodo.25701730). **DOI of the article:** [10.5281/zenodo.25701679](https://doi.org/10.5281/zenodo.25701679).

**Limit:** verified only on the computer of the experiments, in fresh copies and new environments ([report](VERIFICATION_REPORT.md), in `code.zip`). No other person or computer has repeated it, and the training was not repeated.

## Files

| File | Content | Size | Needed for |
|---|---|---|---|
| `code.zip` | the project at the commit in `COMMIT.txt`: code, protocols, results tables, article with its LaTeX source | 17.0 MB | everything, or use the same commit from GitHub |
| `predictions_core.zip` | answers, predictions and probabilities of the 100 final models on the first distractor draw; predictions on the 20 new draws and the 5 random question sets | 9.7 MB | level 1 |
| `stories.zip` | the test stories with 0, 5, 10 and 20 distractors, with the identity of each sentence | 1.1 MB | level 1 |
| `checkpoints.zip` | the 100 final models: 85 of the main study, 15 with the original random noise | 6.7 MB | level 2 |
| `predictions_attention.zip` | the prediction files of the 100 models exactly as they were saved, with attention weights | 138.5 MB | optional |
| `CONTENTS.csv`, `SHA256SUMS.txt` | checksum of every file inside the archives, and of the package files | | |
| `requirements.txt`, `requirements-tested.txt`, `environment.yml`, `verify_artifacts.py` | also in `code.zip`, folder `artifact/` | | |
| `LICENSE`, `LICENSES.md`, `CITATION.cff` | licenses, and how to cite; also in the main folder of `code.zip` | | |
| `THIRD_PARTY.md` | origin and licenses of the material of others | | |

**Not included:** the bAbI archive (download it from its source, see below), models of the development phase, and the text logs. Two logs contain a local path. The training curves of every run are inside its checkpoint.

## Install
Python 3.12. Everything runs on the CPU; no GPU is needed, and none was used in the study. In a virtual environment, from the main folder of the code:

```
python -m pip install -r artifact/requirements.txt
```

or `conda env create -f artifact/environment.yml`. `requirements-tested.txt` lists every package of the environment of our test, for an exact copy on Windows. Building the PDFs of the article (`python reports/article/build.py`) also needs LaTeX (we used MiKTeX 25.12).

## Verify

Every command ends with **PASS** or **FAIL**. `PACKAGE` is the folder with the downloaded files.

```
python artifact/verify_artifacts.py extract PACKAGE
python artifact/verify_artifacts.py files
python artifact/verify_artifacts.py numbers
python artifact/verify_artifacts.py evaluate
```

| Level | Command | What it shows | Time, laptop of 2020 |
|---|---|---|---|
| 0 | `extract`, `files` | the files are complete, and equal to the checksums written directly after the experiments | seconds |
| 1 | `numbers` | the numbers of the article follow from the saved predictions. Three programs that do not use the analysis code. Without bAbI, the second one skips one unplanned analysis and says so | about 5 min |
| 2 | `evaluate` | the saved models give the saved predictions, on stories that are built again from bAbI | 7 to 10 min |
| 3 | see below | the training gives these models | about 2.5 h |

**Level 2 and 3 need bAbI.** Download `https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz` and put it in `data/raw/`. Its SHA-256 must be `84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c`; the program checks it.

By default, level 2 evaluates the first draw, one new draw and one random question set. `--draws all --questions all` evaluates everything (about 45 min).

**Another processor or PyTorch version** can round differently. Level 2 therefore accepts up to 0.1% different predictions for each group and says how many it found. Files that are identical byte for byte are possible only on a similar system.

**Level 3, training from zero.** Use a Git clone without the checkpoints. The programs refuse to run if the code is changed, and never overwrite results, so move the published result files away first.

```
python experiments/lab09/run.py train --jobs 2
python experiments/lab12_followup/followup.py train --jobs 2
```

Level 3 was not repeated for this package. The study itself trained every run once.

**Unit tests**, optional: install `pytest`, set the environment variable `PYTHONPATH=src`, and run `python -m pytest -q`.

## How to read the results
- `reports/article/`: the published article in two layouts and its supplement, with their source. `reports/paper/` is the longer working version from which it was made. Its tables, numbers, figure data and checks are used by the article; its text is superseded. One phrase there, "without a graphics card", is not exact: the computer has a GPU, but it was not used.
- `docs/EXPERIMENT_PROTOCOL.md`: hypotheses and rules, fixed before the formal test (commits `66c95f6`, `a1bee59`).
- `docs/FOLLOWUP_PROTOCOL.md`: rules of the follow-up experiments, fixed before their runs (commit `f205c18`). One background count was wrong: see the dated corrigendum, `docs/FOLLOWUP_CORRIGENDUM.md`.
- `experiments/lab09/RESULTS.md` and `experiments/lab12_followup/RESULTS.md`: all results, also those against our predictions.

**Names in the files:** `standard` is *no noise* in the article (no-RN in the protocol), `random_age` is *extended noise* (extended-RN), `original_rn` is *original noise* (original RN). `distractors` is the test with distractors, `age_shift` is the age-only control.

**Prediction files** (`.npz`, NumPy). In `lab09_final/test` and `lab12_followup/original_rn`: `answers`, and for each condition and budget `<condition>_<budget>_prediction`, `_probability` (of the correct answer) and, in the large archive, `_attention` (question × hop × memory slot). In `draw*.npz`: `<model>|<condition>|<budget>` and the checksum of the stories. In `questions*.npz`: `<task>|new` and `|old` are the two answers (−1: no clear answer), `<model>|random` and `|original` are the predictions. Words are numbers; the list `word2id` is in each checkpoint.

**Checkpoints** (`.pt`, PyTorch). They load in the safe mode: `torch.load(path, weights_only=True)`. Use this option with every version of PyTorch.
