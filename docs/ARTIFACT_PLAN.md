# Plan: publishing the reproducibility package

**Status, 2026-12-27:** package prepared and tested in Lab 12.10 ([verification report](../artifact/VERIFICATION_REPORT.md)). **Nothing is uploaded and no license is chosen.**

## Recommendation
One record on **[Zenodo](https://zenodo.org/)**, linked from GitHub and from the paper. It is free, gives a permanent DOI and keeps versions. Its [limit](https://support.zenodo.org/help/en-gb/1-upload-deposit/80-what-are-the-size-limitations-of-zenodo) is 50 GB and 100 files for each record. We need **172 MB in 5 archives and 9 small files**.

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
| Creators, affiliation, ORCID | **pending: both authors** |
| License | **pending: both authors** |
| Related identifiers | GitHub repository; bAbI source; the paper |

## Decisions for the authors
| Question | Proposal |
|---|---|
| License of the code | MIT, a proposal; needs the agreement of **both** authors |
| License of our data, models and figures | CC BY 4.0, a proposal; needs the agreement of **both** authors. The bAbI sentences keep CC BY 3.0 |
| Exceptions | `paper.bst` keeps the LPPL; the notice of facebook/MemNN stays ([list](../artifact/THIRD_PARTY.md)) |
| Names on the record | the two authors, same order as the paper. **Pending** |
| When to publish | after Lab 12.11, so that the DOI matches the final paper. Zenodo can reserve the DOI before |
| Who uploads | one of the authors, with their own account |

## Before the upload
1. Both authors choose the licenses. Then add `LICENSE`, and change the notes in `pyproject.toml` and `artifact/README.md`.
2. Finish Lab 12.11, commit, and run `make_artifacts.py code` again, because `code.zip` contains the paper.
3. The second author runs levels 0 to 2 on **another computer**.
4. Run `scan_private.py` again on the final files.
