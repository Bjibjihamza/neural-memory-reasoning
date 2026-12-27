# Lab 12.11: editorial review of the manuscript

**Date:** 2026-12-27. **Result:** main text 25 pages (before: 28), 43 pages in total (before: 46), about 16% fewer words in the main sections.
**Limits:** the review took the view of an external NLP researcher, but was made with the same assistance that helped write the paper. It does not replace an external reader. No result, verdict, or experiment changed. The paper is **not declared submission-ready**.

## 1. What an external reader would criticize, and what we did
| Problem | Change |
|---|---|
| The same results were told in full five times | The introduction gives five short findings; the discussion no longer repeats the results; the conclusion is shorter |
| The contribution was hard to state | "A measurement, not a new technique", with the ideas that come from earlier work |
| Method details interrupted the argument | Moved to the appendices (Section 2) |
| Six kinds of evidence in one long text | The discussion starts with a list: supported, observed, found in the follow-up, proposed |
| Internal commit numbers in the text | Only in Figure 3 and the appendices |

## 2. Moved to the appendices, not deleted
| Content | Now in |
|---|---|
| Learning-rate schedule, commits of the protocol | A |
| Cut stories, 11 training questions without an answer; ages covered by extended-RN | B |
| Estimate of the number of seeds for H5 | C |
| Exact times of the rehearsal, earlier use of seeds 42 to 44 | E |
| Types of errors and their reference | F |
| Old Figure 16 (unplanned analysis), now Figure A9 | G |

Removed: repeated sentences and some values of single seeds that Table A1 and Table A8 contain.

**Correction (Lab 12.12A):** this review had also removed the note that three QA1 test questions occur in our validation split. That was a mistake; the note is back in Section 3.1. A caveat about H5 was put back in the Discussion.

## 3. Claims made more careful
| Before | Now |
|---|---|
| H1 shows that the tasks "need several reading steps in our models" | "With our recipe, a single reading step was not enough to learn these tasks" |
| The loss is reduced "by an amount that depends on the ages" that the noise covers | Removed: the two noises also differ in amount and placement |
| The rationale for P "was wrong" (conclusion) | "part of the rationale was wrong": the part about attention was not tested |
| Table 1: a person "unrelated to its story" | "unrelated to the question", as in the method |

Added: with the original noise, new QA2 questions with an anchor at age 8 or more hardly improve (35.4% to 36.7%).

**Unchanged:** the ten verdicts, the evidence labels, the interval and fragility of P, the six findings that our explanation does not cover, all ten limitations, and the five next experiments.

## 4. Figures, tables, references
- All 24 figures and 18 tables are kept and cited in the text. Every page was read in its final layout.
- 42 references, all cited, none missing. Titles and authors of the 11 references with an arXiv link agree with arXiv. The other entries were checked in Lab 12.12A (all but Holm, 1979).
- Captions of Figures 3 and A2 and Table 1 rewritten.
- Two bibliography lines are 0.5 mm too wide. Not visible in print.

## 5. New statements, all drafts
| Statement | Open |
|---|---|
| Author contributions | the roles of each author; only the authors know them |
| AI assistance | names of the tools, rules of the course, and the sentence on what the authors reviewed |
| Reproducibility | – |
| Data and code availability | link, DOI, licenses |
| Acknowledgments | everything |

**The AI statement must describe what really happened.** The draft says that AI assistants helped with code, analyses, figures, related work, and the text. Please check that each part is true and complete, and confirm the review sentence only if both authors did it.

## 6. Checks after the revision
| Check | Result |
|---|---|
| Numbers against the raw predictions | 758 and 741, none wrong |
| Values in the figures | 395 and 221 agree |
| Result tables, experiments, protocols | unchanged |
| Undefined references or numbers | none |
| Overleaf package | compiled from the zip alone, 43 pages |
| Abstract | 200 words (limit 200) |

## 7. Weaknesses that editing cannot repair
Five training seeds, one data split, synthetic stories, one easy type of distractor, and test questions used in several stages. At 25 pages, the paper is still far longer than a conference paper (8 pages at ACL).
