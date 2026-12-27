# Verification report of the reproducibility package

**Date:** 2026-12-27 (Lab 12.10). **Tested code:** commit `5704820`. Later changes: this report, two numbers of the README, and one line of `verify_artifacts.py` that avoids unpacking the same file twice; `extract` and `files` were tested again. `code.zip` was built again in Lab 12.12A with the edited paper (Labs 12.11 and 12.12A); the data archives are the same files. **Published:** no. **License:** none chosen yet.
**Limit:** all tests ran on **one computer**, the one of the experiments, with new copies and a new Python environment. The scripts were written with the same assistance as the study. A test by the second author on another computer is still needed.

## 1. Package

| File | Files inside | Size |
|---|---|---|
| `predictions_core.zip` | 125 | 9.7 MB |
| `stories.zip` | 4 | 1.1 MB |
| `checkpoints.zip` | 100 | 6.7 MB |
| `predictions_attention.zip` | 100 | 138.5 MB |
| `code.zip` | the project | 15.8 MB |
| 9 small files (documents, checksums, environment, verification script) | | 0.1 MB |
| **Total** | | **171.8 MB** |

It contains all 100 final runs (85 and 15), the 20 new draws and the 5 random question sets. Built twice, the four data archives are identical.

## 2. Tests in a fresh clone, with a new environment

| Test | Result |
|---|---|
| Archives and unpacked files against their checksums | all correct |
| 228 published files against the lists written directly after the experiments | 228 equal (the prediction files without attention are made from them) |
| Level 1: `raw_check.py`, main study | 758 numbers, none wrong |
| Level 1: `followup_check.py`, follow-up | 741 numbers, none wrong |
| Level 1: `statistics_check.py`, intervals, bootstraps, verdicts | 732 statistics, none wrong |
| Level 2: test stories built again from bAbI, downloaded from its source | equal for the three tasks |
| Level 2: the 100 models evaluated again on the first draw | 829,750 predictions, **0 different**; largest difference of a probability 0.000005 |
| Level 2: the 20 new draws | 14,678,780 predictions, **0 different**; checksums of all stories correct |
| Level 2: the 5 random question sets | 1,015,000 predictions, **0 different** |
| Unit tests | 61 passed, 2 skipped (they apply only before the freeze) |
| Facts of the method and tables of the paper, made again | no file of the project changed |
| Level 3: training from zero | **not repeated** (no new training in this lab) |

The new environment uses another build of NumPy than the experiments, so the files are not identical byte for byte, but all predictions are.

**Does the check notice damage?** Yes: after we changed 30 predictions in one file, `files`, `raw_check.py` and `extract` failed, and a damaged archive was refused.

**One problem found and corrected:** in a copy without bAbI, `followup_check.py` stopped with an error. It now skips the one analysis that needs bAbI and says so.

## 3. Statistics that were still open
`reports/paper/checks/statistics_check.py` starts from the raw predictions and the stories. It imports no code of the project and uses another random generator, another way to draw, and 40,000 repetitions instead of 10,000.

| Statistic | Checked | Result |
|---|---|---|
| Story intervals: 10 hypotheses, 23 quantities of the 20 draws, 18 answers O1 to O3 | 102 limits | agree |
| Crossed bootstraps (seeds, draws, stories) | 46 limits | agree |
| Label of each hypothesis in each new draw | 160 | equal |
| Draws with the original label | 23 | equal: P 16, **H3 18, H5 19** of 20 |
| Verdicts, averaged labels, readings, answers O1 to O3 | 10, 8, 23, 18 | equal |
| Means, seed intervals, Holm values | 342 | equal |

Bootstrap limits contain chance. They must agree within 5 standard errors; the largest difference is 0.12 points, the median 0.02.

H3 is *inconclusive* instead of *not supported* in 2 draws. H5 is *supported* instead of *inconclusive* in 1 draw. The published readings do not change.

## 4. Frozen follow-up protocol
`docs/FOLLOWUP_PROTOCOL.md` is again identical to the frozen commit `f205c18`. The wrong background count (oldest anchor age 6 and 7; exact: 8 and 9) is now in a separate, dated [corrigendum](../docs/FOLLOWUP_CORRIGENDUM.md), which the paper names in Appendix G. No rule or answer depends on it.

## 5. Private information
`scan_private.py` reads every file, also inside archives, models, notebooks and PDF files: paths with user names, e-mail addresses, keys, phone numbers. **Nothing found in the package.** We looked at the 55 pictures of the project by eye: only plots and diagrams.

**To know:**
- Two text logs contain a local path. They are not in the package. The checksum list of Lab 09 still names the logs.
- The checkpoints' launch records are not included either.
- The **history of the public GitHub repository** shows the e-mail address of the commits. This is outside the package and was already public.
- The package names both authors, as the public repository already does.

## 6. Open
| Point | Who |
|---|---|
| Licenses: MIT for the code and CC BY 4.0 for our data are only proposals | both authors |
| Author details, ORCID, Zenodo account | both authors |
| Levels 0 to 2 on another computer | second author |
| New `code.zip` after Lab 12.11, because it contains the paper | next lab |
