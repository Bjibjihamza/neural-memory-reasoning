# Plan: publishing the reproducibility package

**Status, 2026-12-27:** package prepared and tested in Lab 12.10 ([verification report](../artifact/VERIFICATION_REPORT.md)). **Nothing is uploaded.** Updated in Lab 12.12: sole author Hamza Bjibji; MIT and CC BY 4.0; two linked Zenodo records, one for the manuscript and one for the package.

## Recommendation
Two linked records, manuscript and package, on **[Zenodo](https://zenodo.org/)**, linked from GitHub and from the paper. It is free, gives a permanent DOI and keeps versions. Its [limit](https://support.zenodo.org/help/en-gb/1-upload-deposit/80-what-are-the-size-limitations-of-zenodo) is 50 GB and 100 files for each record. We need **172 MB in 5 archives and 9 small files**.

| Option | For | Against |
|---|---|---|
| **Zenodo** | DOI, permanent, versions, made for research | a published version cannot simply be replaced; corrections are new versions |
| GitHub Release | next to the code, very easy | no DOI, can be deleted or changed |
| Hugging Face | good for models and data | more work, less usual for raw results |
| Files in Git | nothing to download separately | makes the repository heavy forever; against our own rule |

## Content
All **100 final runs** (85 of the main study, 15 with the original noise) and all follow-up results.

| Archive | Content | First plan (85 runs) | Now |
|---|---|---|---|
| `predictions_core.zip` | predictions and probabilities of 100 models; 20 new draws; 5 random question sets | 3 MB | **9.7 MB** |
| `stories.zip` | test stories with distractors, and the attribution to bAbI | 1 MB | **1.1 MB** |
| `checkpoints.zip` | the 100 models | 6 MB | **6.7 MB** |
| `predictions_attention.zip` | the original files of 100 models, with attention | 104 MB | **138.5 MB** |
| `code.zip` | the project at one commit | – | **15.8 MB** |

**Not included:** the bAbI archive, development models, and text logs (two contain a local path).

`artifact/make_artifacts.py` builds everything from `outputs/`. It stops if a file differs from the checksums written directly after the experiments. The same files always give the same archives.

## Levels of verification
0 files, 1 numbers, 2 evaluation of the saved models, 3 training from zero. Commands: [`artifact/README.md`](../artifact/README.md).

## Draft of the Zenodo record
| Field | Draft |
|---|---|
| Type | Dataset (the code is included as one archive) |
| Title | Reproducibility package for "When Does Neural Memory Fail? Investigating Distractors in Multi-Hop Reasoning" |
| Description | Final models, predictions, test stories and checks of a study of end-to-end memory networks on bAbI QA1 to QA3 with distractors. Evidence: 5 training seeds, synthetic stories |
| Keywords | memory networks, bAbI, distractors, multi-hop question answering, temporal encoding, reproducibility |
| Creator | Hamza Bjibji, ENSA Tétouan, Abdelmalek Essaâdi University, ORCID 0009-0006-5906-9805 |
| License | CC BY 4.0; original code MIT; third-party material keeps its license |
| Related identifiers | GitHub repository; bAbI source; the paper |

## Before the publication
1. The author finishes the review of the manuscript.
2. Reserve both DOIs, and put them in the manuscript, `CITATION.cff` and `artifact/README.md`.
3. Commit, then `make_artifacts.py public`, all checks, and `scan_private.py`.
4. Upload to the drafts, compare the checksums, final approval of the author, publish.
