# Lab 12.9: audit of the revised manuscript

**Audited version:** the paper after the integration of the follow-up experiments. **Date:** 2026-12-27.
**Limit:** made with the same assistance that helped write the paper, so it is **not independent**. The paper is **not declared submission-ready**.

## 1. Findings of the first audit
| Finding ([list](PAPER_AUDIT.md)) | Now |
|---|---|
| **M1** The effect may come from leaving out the original noise | **Answered in part.** It is smaller but persists (QA2: 23.3 to 15.8 points). QA3 is inconclusive. The complete published model is still untested |
| **M2** One draw of distractors | **Answered.** 20 new draws; P holds in 16, the minimum of our rule. Five training seeds remain the main weakness |
| **O2** No test with random questions | **Done.** The result weakens the paper's view of clean accuracy and is in the abstract |
| **M7** Readers cannot verify the numbers | **Open.** The package is ready ([report](../artifact/VERIFICATION_REPORT.md)), not published |
| The other findings | Corrected in Lab 12.8A; checked again here |

## 2. Where each claim stands
| Claim | Level | Main limit written next to it |
|---|---|---|
| P: content costs 5.4 points on QA2 | confirmatory | size uncertain [0.7, 10.0]; 16 of 20 new draws |
| Extended-RN raises accuracy (H4) | confirmatory | same range in training and test; the QA1 value was a favorable draw |
| Hops and robustness (H5) | confirmatory | inconclusive, also on new draws |
| Age contrast larger than content contrast, no-RN | exploratory, stable on 20 draws | ordered contrasts, easy distractors |
| The age contrast persists with original RN | follow-up, rules fixed before running | same test questions; our implementation; QA3 inconclusive |
| Clean accuracy overstates what the models can do | follow-up | unusual inputs; says nothing for or against reasoning |
| Losses depend on ages that rarely carried the answer | post-hoc | incomplete; several findings do not fit |

## 3. Problems found and corrected during this integration
- **Wrong count in the frozen follow-up protocol.** Oldest anchor age in training with original RN: 8 and 9 (QA2, QA3), not 6 and 7. No rule depends on it. Recorded in a dated [corrigendum](FOLLOWUP_CORRIGENDUM.md) and in Appendix G; the frozen file is unchanged.
- The Lab 12.8 figures broke three rules of the visual identity (cut accuracy axis, dashed lines, circle and square markers). The figures of the paper were drawn again.
- The 57.8% on QA2 concerns only new questions whose answer differs from the original one. The text now says it.

## 4. Checks
| Check | Result |
|---|---|
| Original numbers against raw predictions (`raw_check.py`) | 758 recomputed, none wrong |
| Follow-up numbers against raw predictions (`followup_check.py`) | 741 recomputed, none wrong |
| Drawn values of the figures (`check_figures.py`) | 395 and 221 agree; Figure 16 is covered by `followup_check.py` only |
| Numbers printed before the integration | none changed |
| Build | no undefined reference or number; two bibliography lines 0.5 mm too wide |
| Lab 09 files, frozen protocol, `src/`, `configs/` | unchanged |

**Completed in Lab 12.10** with separate code (`statistics_check.py`): story intervals, crossed bootstraps, Holm values, answers O1 to O3, and the label of each of the 160 pairs of hypothesis and draw. 732 statistics, none wrong; H3 keeps its label in 18 of 20 draws, H5 in 19. Bootstrap limits use other random numbers, so they agree only up to a small random error (largest difference 0.12 points).

## 5. Remaining weaknesses
1. Five training seeds. No writing can repair this.
2. The same test questions were used in every stage.
3. Length: the main text ends on page 28 (25 after Lab 12.11).
4. Nobody outside the project has read the paper.
5. Pending from the authors: names and affiliation, acknowledgments, AI-assistance statement, public link, licenses, and the second author's reading of the follow-up protocol.
