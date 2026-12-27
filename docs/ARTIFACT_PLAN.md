# Plan: publishing the raw experimental artifacts

**Status:** proposal, 2026-12-27. Nothing has been uploaded.

## Recommendation
Publish one record on **[Zenodo](https://zenodo.org/)** and link it from GitHub and from the paper. Zenodo is free, gives a permanent DOI and keeps versions. Its [limit](https://support.zenodo.org/help/en-gb/1-upload-deposit/80-what-are-the-size-limitations-of-zenodo) is 50 GB and 100 files for each record. We need about **0.11 GB in 4 archives**.

| Option | For | Against |
|---|---|---|
| **Zenodo** | DOI, permanent, versions, made for research | a published version cannot simply be replaced; corrections are new versions |
| GitHub Release | next to the code, very easy | no DOI, can be deleted or changed |
| Hugging Face | good for models and data | more work, less usual for raw results |
| Files in Git | nothing to download separately | makes the repository heavy forever; against our own rule |

## Content

| Archive | Content | Size | What a reader can do | Time |
|---|---|---|---|---|
| **1. `predictions_core.zip`** | answers, predictions and probabilities of the 85 runs, without attention | about 3 MB | recompute all accuracies, contrasts, seed intervals and p-values | seconds |
| **2. `checkpoints.zip`** | the 85 selected models | 6 MB | evaluate all models again | about 5 min |
| **3. `distractors.zip`** | the test stories with distractors, with sentence identities | 1 MB | check the stories and the ages; needed for the story intervals | seconds |
| **4. `predictions_full.zip`** | the original prediction files, with attention | 104 MB | check attention; compare with our checksums | minutes |

Outside the archives: `README.md`, `LICENSE`, `SHA256SUMS.txt`, and the commit of the code.

**Not included:** the bAbI archive (link and checksum are enough; readers download it from its source), development runs, and the training logs. One log contains a local path with a user name, and the training curves are already in Git.

## Three levels of verification
1. **Numbers** (seconds, archive 1): `python reports/paper/checks/raw_check.py`
2. **Evaluation** (about 5 minutes on our computer, archive 2 and bAbI): run the models again and compare with the published predictions
3. **Training** (about 2 hours, code and bAbI): the 85 runs from zero

**Already tested:** in a fresh clone, level 1 gives 758 matching numbers, and level 2 gives files identical byte for byte. This was on the same computer; another computer may give very small differences in the probabilities, so the check must compare predictions and accuracies, not only checksums.

## What must be prepared
1. `scripts/make_artifacts.py`: builds the archives and the checksums from `outputs/`, and stops if a file differs from `experiments/lab09/outputs_sha256.txt`.
2. `scripts/verify_artifacts.py`: one command for levels 1 and 2, with a clear pass or fail. The current runner refuses to overwrite `results_test.csv`, so this script must write to a new folder.
3. Checkpoints are PyTorch files. They load in the safe mode (`weights_only=True`), the default in recent versions of PyTorch such as ours; the README must ask for it with older versions.
4. A search for private information in all files before the upload.
5. A test of the complete package by the second author, on another computer.

## Third-party material, checked on 2026-12-27

| Material | License | Where we saw it | Consequence |
|---|---|---|---|
| bAbI stories (test distractors, examples) | CC BY 3.0 | `LICENSE.txt` inside the official archive | Allowed with attribution and a note that we changed the stories. The original sentences keep CC BY 3.0 |
| MemN2N code of Facebook | BSD license, `LICENSE` in github.com/facebook/MemNN | official repository | No file is copied. One test function in `experiments/lab12_followup/followup.py` translates a few lines: keep its notice and add the BSD text to the package |
| `reports/paper/style/paper.bst` | LaTeX Project Public License | header of the file | Changed copy of `plainnat.bst` under a new name. Keep this license; MIT does not apply to this file |

A file `THIRD_PARTY.md` must list these three before the release. This is our reading of the license texts, not legal advice.

## Decisions for the authors

| Question | Proposal |
|---|---|
| License of the code | MIT, approved as a proposal; needs the agreement of **both** authors. The repository is public and has none today, so others have no clear right to reuse it |
| License of the artifacts | CC BY 4.0, approved as a proposal; needs the agreement of **both** authors, with attribution to bAbI (CC BY 3.0), because archive 3 contains its sentences |
| Names on the record | the two authors, same order as the paper. **Pending** |
| When to publish | after the corrections of the [audit](PAPER_AUDIT.md), so that the DOI matches the final paper. Zenodo can reserve the DOI before |
| Who uploads | one of the authors, with their own account |
