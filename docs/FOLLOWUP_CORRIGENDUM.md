# Corrigendum to the follow-up protocol

**Date: 2026-12-27, after the results.** The [frozen protocol](FOLLOWUP_PROTOCOL.md) stays exactly as in commit `f205c18`. This separate file corrects one background count. **No rule, seed, run, decision or answer changes.**

**What is wrong.** Section "12.8C", table under *What we expect, and why*: the ages of the anchor (the supporting fact about the object) in training with the original random noise.

| | Protocol: QA1 / QA2 / QA3 | Exact: QA1 / QA2 / QA3 |
|---|---|---|
| Training questions with the anchor older than age 4 | 1.1% / 4.0% / 4.2% | 1.1% / 4.1% / 4.4% |
| **Oldest anchor age in training** | 5 / **6** / **7** | 5 / **8** / **9** |
| Test questions whose anchor is older than that, 20 distractors | 55% / **37%** / **14%** | 55% / **26 to 32%** / **7 to 9%** |

Ages above 6 are extremely rare: 0.01% (QA2) and 0.04% (QA3) of the training presentations. The last row depends on the seed, because the oldest age is a rare event.

**Why.** The first counts were not saved with a script. The most likely reason is that they covered only part of the noise of the 60 training epochs, and so missed rare ages.

**How the exact values were found.** `reports/paper/checks/followup_facts.py` replays the batches and the noise of the 15 runs, without training. The replay ends in the generator state saved in each checkpoint. All counts: `reports/paper/checks/followup_facts.csv`.

**What it affects.** The table only motivated our predictions. The predictions stay as written and are judged as written. The paper uses the exact values and mentions the correction in Appendix G.

**History.** In commit `30fc510`, this note was inside the protocol file. It was moved here on the same day, so that the frozen file is unchanged.
