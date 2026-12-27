# Paper plan

**Status: narrative, outline, figures and tables approved by the team on 2026-12-27.** No new training or experiment is planned. Also approved the same day: literature review, scientific positioning, visual identity, the 20 final figures and the LaTeX foundation (one-column appendix, new order of the appendices). The text is written and approved in batches: see Section 6.

**Title (unchanged):** *When Does Neural Memory Fail? Investigating Distractors in Multi-Hop Reasoning*

Marks, as in the [inventory](PAPER_INVENTORY.md): **[C]** confirmatory, **[C*]** confirmation of a development result, **[E]** exploratory, **[H]** post-hoc, **[D]** development, **[M]** method.

---

## 1. The story

| Layer | Role in the paper | Evidence |
|---|---|---|
| **Narrative 1** (motivation) | Do more hops help when distractors are added? This is where we started | H1 [C*], H5 [C], inconclusive |
| **Narrative 2** (center) | **A distractor test changes two things: the content of the memory and the age of every sentence. In our models, a large part of the loss comes with the ages** | P, H2, H4 [C]; the comparison of the two parts [E] |
| **Narrative 3** (explanation) | Why ages matter: the model learned ages only for the sentences that carried the answer | Lab 10 [H] |

**The story in five steps**
1. We ask if more hops resist distractors better.
2. We notice that adding sentences also makes the old sentences older. We build a control that changes only the ages.
3. Before opening the test set, we predict that ages explain little on QA2, and that content costs at least 5 points.
4. Content does cost about 5 points, but ages cost 23. **Our prediction was met, and the reasoning behind it was wrong.** This is the turning point.
5. We look inside the models to understand why. This part is post-hoc, and it does not explain everything.

**Central claim, with its exact strength**

> With standard training, the age part is larger than the content part in every configuration that learned the clean task (5 of 5), at every level (5, 10, 20) and for every seed: 75 of 75 comparisons. **[E]**

This comparison was **not** one of our hypotheses. The abstract must say "we observe", not "we confirm".

**The 75 comparisons are not 75 independent observations.** The three levels use the same models, the same questions and nested distractors, and the models share the test stories. So: no test, no p-value and no "75 successes" argument. We describe the pattern as *"in every seed, at every level"*, and the unit of replication stays the training seed (5 per configuration). The confirmatory support around it is P, H2 and H4.

### Names used in the paper

| Name in the paper | Meaning | Name in our files |
|---|---|---|
| **no-RN** | MemN2N trained with normal ages, **without** the random noise (RN) of the original recipe | `standard` |
| **extended-RN** | the RN principle with 0 to 20 empty ages, whatever the story length | `random_age` |
| **original RN** | 0 to 10% of empty ages (Sukhbaatar et al., 2015). **We did not train this condition** | none |
| **age contrast** | accuracy on clean stories − accuracy on the same sentences with shifted ages | `age_part` |
| **content contrast** | accuracy with shifted ages − accuracy with the distractors | `content_part` |

**The two contrasts are not an independent causal decomposition.** They add up to the total drop by construction, because the shifted condition is between the two others. The content contrast is measured **at the shifted ages**; the other order (distractors present, ages normal) was not measured, and the two changes may interact. So we write "the drop when only the ages change" and "the further drop when the distractor sentences are added". We do not write "caused by", "due to", "explains x% of the loss" or "independent effects".

The files, the frozen protocol and this plan keep the old names; only the paper and its figures use the new ones.

### What we may claim as a contribution

| Claim | Allowed wording | Not allowed |
|---|---|---|
| Age-shift control | "We use a control that gives each clean sentence the age it would have in the longer story" | "the first control of length": Levy et al. (2024) already separate length from the type of padding in LLMs |
| Random-age training | "A stronger variant of the random noise of Sukhbaatar et al. (2015)" | "a new method". **The original paper already adds 10% of empty memories to regularize `T_A`**, and Ruoss et al. (2023) randomize positions in Transformers |
| Evaluation | "Hypotheses, minimum effects and rules were fixed and committed before the test set was opened" | "preregistered": there was no public registry and no third party |
| Mechanism | "A post-hoc analysis suggests" | "we show", "we prove", "the cause is" |
| Primary result | "a positive estimated effect with substantial uncertainty in its magnitude, supported by our predefined criteria" | "significant" alone, "strong", "robust" |

"To our knowledge" may appear only after the literature search of Section 5 is finished.

### Abstract: content plan (at most 200 words, ACL rule)
Question; confound; design (85 runs, frozen protocol, 3 tasks); primary result with its interval; loss from ages, "we observe"; random-age training; H5 inconclusive; post-hoc explanation; main limit (five seeds, synthetic data).

---

## 2. Outline and page budget
Target: **19.0 pages** of main content, without references and appendices. It is a target, not a strict limit, and **no scientific evidence is removed only to meet it** (team decision). Fig. 11 may move to the appendix if space becomes an issue, because Fig. A4 contains it. "Floats" are figures and tables with their captions.

| § | Section | Pages | Floats |
|---|---|---|---|
| – | Title and abstract | 0.6 | – |
| 1 | Introduction | 1.6 | Fig. 1 |
| 2 | Related Work | 1.8 | – |
| 3 | Background: Tasks and Model | 1.7 | Fig. 2, Table 1 |
| 4 | Distractors and the Age-Shift Control | 1.7 | – |
| 5 | Experimental Protocol | 1.9 | Fig. 3, Table 2 |
| 6 | Confirmatory Results | 2.6 | Table 3, Figs. 4, 5 |
| 7 | Exploratory Results: Ages Against Content | 1.5 | Figs. 6, 7, 8 |
| 8 | Post-Hoc Analysis: Why Do Ages Matter? | 3.0 | Figs. 9, 10, 11, 12 |
| 9 | Discussion | 1.4 | Table 4 |
| 10 | Limitations | 0.8 | – |
| 11 | Conclusion | 0.4 | – |
| | **Total** | **19.0** | 12 figures, 4 tables |

About 4 pages are floats and 15 pages are text, so roughly 12,000 words. This is an estimate (about 800 words for a full page); it will be checked with the real template.

### 1 Introduction (1.6)
- 1st paragraph: memory models must ignore irrelevant facts. The question of hops (narrative 1).
- 2nd: the hidden change. Adding a sentence also shifts the age of older ones. **Fig. 1**.
- 3rd: what we did, in four sentences.
- 4th: findings, in the order P, ages, random ages, hops inconclusive, mechanism. Each with its status.
- 5th: contributions, three modest points: the control and its use; a fixed protocol with every seed and every failed prediction; a post-hoc analysis of temporal embeddings.
- Say here, and not only at the end, that our reasoning about ages on QA2 was wrong.

### 2 Related Work (1.8)
Closest work includes Sinha et al. (2022), Kiyono et al. (2021) and Tao et al. (2023). Five paragraphs, one per theme of Section 5: memory networks and bAbI; distractors and irrelevant context; position, length and time; shortcuts and multi-hop evaluation; attention as explanation, and good practice in evaluation. Each paragraph ends with the difference to our work.

### 3 Background: Tasks and Model (1.7)
- 3.1 bAbI QA1–QA3: one example, supporting facts, sizes, split. **Table 1**.
- 3.2 MemN2N: memory, attention, hops, `H`, temporal encoding with equations for `T_A` and `T_C`. **Fig. 2**.
- 3.3 What we changed from the original paper: no position encoding, no linear start, no RN in the no-RN condition, 60 epochs, no choice of the best of 10 runs. Not a full reproduction.
- 3.4 Baseline. Call it **"BoW classifier"**: in the original paper, "BoW" is the name of a sentence encoding, and readers could confuse them.

### 4 Distractors and the Age-Shift Control (1.7)
- 4.1 How distractors are made: unrelated people, nested levels, answer checked by a rule-based reader.
- 4.2 The confound, with the definition of age.
- 4.3 The control, next to the position shifts of Sinha et al. (2022) and the length control of Levy et al. (2024). Definition of the **age contrast** and the **content contrast**. Say at once that they add up by construction, depend on the order of the two changes, and are not independent causal effects.
- 4.4 Opens with the original RN, then defines **extended-RN** and **no-RN**, with the small table of the literature review (largest number of empty ages: 1, 5 and 5 against 20).
- 4.5 Eligible questions and memory limit (QA3).

### 5 Experimental Protocol (1.9)
- 5.1 Design: 85 runs, seeds, recipe. **Table 2**.
- 5.2 Development before the freeze: `H` and the recipe were chosen on validation data [D]. 2-hop was added because 1-hop fails on QA2.
- 5.3 Hypotheses and predicted minimum effects. **What we already knew** for each: H1 and H4a are confirmations.
- 5.4 Statistical rules: paired differences, two intervals, Holm, three verdicts.
- 5.5 The three levels of evidence and their order in time. **Fig. 3**. Write "first formal test evaluation after the protocol freeze", **not** "the test set was opened once": Lab 01 read the test files to compute descriptive statistics (numbers of stories and questions, mean numbers of sentences and supporting facts). No model was run on them before Lab 09. Frozen content: `66c95f6`; `a1bee59` marks it as frozen.

### 6 Confirmatory Results (2.6)
- 6.1 Data checks: 85 of 85 runs, coverage, 13 repeated QA1 questions.
- 6.2 Accuracy of all models. **Table 3**. Which models did not learn the clean task.
- 6.3 Primary hypothesis P [C], with the five values, and in the same subsection its fragility [H], marked as post-hoc. **Fig. 5**.
- 6.4 Secondary hypotheses. **Fig. 4**. H3 (not supported) and H5 (inconclusive) get as much space as the supported ones.

### 7 Exploratory Results: Ages Against Content (1.5)
- 7.1 Curves by level. **Fig. 6**.
- 7.2 The central observation: age contrast next to content contrast. **Fig. 7**.
- 7.3 Extended-RN training reduces the loss **and** the variation between seeds. **Fig. 8**: its part (b) shows H4a to H4c, which are confirmatory; say it in the text.
- 7.4 Why 1-hop on QA2 and QA3 says nothing about robustness.
- 7.5 The turning point: why "only 1% unseen ages" was the wrong count.

### 8 Post-Hoc Analysis: Why Do Ages Matter? (3.0)
Opens with a fixed sentence: *"All analyses in this section were chosen after the test results. They use the same trained models."*
- 8.1 The age of the anchor in training, and the step at age 5. **Fig. 9**. Say that a gap of 5 leaves 90% at age 5 when the anchor was the last sentence: the age alone does not explain everything.
- 8.2 The same gap at two places, with the claims written before the check. **Fig. 10**.
- 8.3 Temporal embeddings: ages seen but never useful (QA1), and the different picture of QA3. Frequency of a position (Tao et al., 2023) against its role for the answer (Ko et al., 2020). **Fig. 11**.
- 8.4 One example of failure, chosen by a rule. **Fig. 12**. Errors keep the person and lose the order.
- 8.5 What the explanation does not cover: 88% with a known anchor age; QA3 varies between seeds; the test with only one table was invalid.

### 9 Discussion (1.4)
- 9.1 Answer to the title: when does this memory fail? **Table 4**, what we expected and what we found.
- 9.2 What it means for distractor tests: report a control for position or age.
- 9.3 Hops: what we can say and what we cannot.
- 9.4 Relation to larger models: **a question for future work, not a conclusion**. We tested no Transformer.
- 9.5 The next experiment: the new hypothesis of Lab 10, and more seeds.

### 10 Limitations (0.8)
L1 to L8, L16 and the new L18 (no-RN is not the original recipe), L19 (no test with a random question) and L20 (seeds change only the training) of the inventory, the most serious first. The others go where they matter (QA3 selection in Section 4, for example).

### 11 Conclusion (0.4)
Three sentences of results with their strength, one of limits, one of advice.

### After the main content (not counted)
Acknowledgments; statement on tools and assistance (course rules); data and code availability; references; appendices.

---

## 3. Figures
**Approved on 2026-12-27: 12 figures in the main text, 8 in the appendix.** Files, data, status and draft captions: [figure inventory](../reports/paper/figures/FIGURES.md). Look: [design system](../reports/paper/figures/DESIGN_SYSTEM.md).

### Main text

| Fig. | Message, in one sentence | Width | Mark |
|---|---|---|---|
| **1** | Adding a sentence changes content **and** ages; the matched control changes only the ages | 1 column | [M] |
| **2** | An age enters the model at two places | 2 columns | [M] |
| **3** | What was decided before and after the first formal test evaluation | 2 columns | [M] |
| **4** | Ten predictions: P supported; among nine others, seven supported, one not, one open | 2 columns | [C] |
| **5** | The size of the primary effect depends on the seeds | 1 column | [C] + [H] |
| **6** | Accuracy falls with distractors, and most of the fall is there with ages only | 2 columns | [E] |
| **7** | The age contrast is larger than the content contrast in all models that learned the task | 2 columns | [E], contains P |
| **8** | Extended-RN training removes most of the loss, without a cost on clean stories | 1 column | [C] in (b), [E] in (a) |
| **9** | The model met the key fact only at ages 0 to 4, and accuracy falls there | 2 columns | [H] |
| **10** | The same gap hurts after the anchor, much less before it | 2 columns | [H] |
| **11** | The learned score of an age is not the same on the three tasks | 2 columns | [H] |
| **12** | Hop 1 jumps to an older event about the same object | 2 columns | [H] |

### Appendix

| Fig. | Content | Mark |
|---|---|---|
| A1 | Training curves of the 85 runs | [M] |
| A2 | An order-sensitive limitation of the BoW classifier | [M] |
| A3 | Story length, depth of the supporting facts, positions of the distractors | [M] |
| A4 | Score by age for the three hops and three tasks | [H] |
| A5 | Validation version of Fig. 10 | [H] |
| A6 | An example that stays correct | [H] |
| A7 | Development: model and recipe choices | [D] |
| A8 | Types of errors, and accuracy by known or new anchor age | [H] |

**Not used:** the Lab 07 result figures, `fig08_age_shift_control`, `fig_age_shift_diagnostic`, `fig09_dev_accuracy`, the Lab 10 pilot, and the illustration of the proposal. They use other settings or development data.

### Rules for publication quality
- **Size:** drawn at final size, 7.7 cm (one column) or 16.0 cm (two columns). No scaling in LaTeX.
- **Text:** Times-like font, at least 7.5 pt in the printed figure. Panel letters (a), (b).
- **Format:** vector PDF with embedded fonts, SVG kept beside it.
- **Color:** the model colors of the project, checked for color-blind readers. Never color alone: also line style, marker or label, so that a gray print is readable.
- **Honest drawing:** every seed visible, accuracy axes from 0 to 1, no cut axis, predicted minimum shown.
- **Status in every caption:** the first words are *Confirmatory*, *Exploratory* or *Post-hoc exploratory*, then test or validation, number of questions, seeds, meaning of lines and intervals.
- **No title inside the figure:** the caption does this work.
- **Diagrams** in TikZ or Matplotlib, never generated images.
- **Check:** each figure is compared with its CSV by a test, and looked at in color and in gray.

---

## 4. Tables

| Table | Content | Width | Source | Place |
|---|---|---|---|---|
| **1** | Data: sizes, supporting facts, story length, coverage, cut stories, overlap | 1 column | inventory, `data_test.csv` | § 3 |
| **2** | Models, parameters and training recipe | 1 column | protocol | § 5 |
| **3** | Test accuracy, all models and conditions, mean ± standard deviation | 2 columns | `main_table.tex` | § 6 |
| **4** | What we expected and what we found, with the status | 2 columns | inventory, X1 to X7, shortened to five lines | § 9 |
| A1 | The ten hypotheses with all numbers | 2 columns | `hypothesis_table.tex` | appendix |
| A2 | Total, age and content parts of 3-hop by seed | 2 columns | `three_hop_parts_by_seed.csv` | appendix |
| A3 | Sensitivity of P | 1 column | `posthoc_P_*.csv`, `posthoc_sign_flip.csv` | appendix |
| A4 | The seven post-hoc claims, limits and results | 1 column | `posthoc_test_claims.csv` | appendix |
| A5 | Attention by hop and kind of sentence | 2 columns | `attention_by_kind.csv` | appendix |
| A6 | Convergence study [D] | 1 column | `convergence.csv` | appendix |
| A7 | Our clean errors next to the published ones | 1 column | see below | appendix |

**Fig. 4 and Table A1 show the same numbers.** We keep the figure in the text and the table in the appendix.

**Table A7, published values read in the PDF** (Sukhbaatar et al., 2015, Table 3, 10k, error in %):

| | QA1 | QA2 | QA3 |
|---|---|---|---|
| Published, 3 hops, BoW sentences | 0.0 | 0.6 | 17.8 |
| Published, 3 hops, PE + LS + RN | 0.0 | 0.3 | 9.3 |
| Published, **1 hop**, PE + LS, joint | 0.0 | 62.0 | 80.0 |
| Ours, 3-hop, standard, mean of 5 seeds | 0.0 | 0.2 | 6.0 |
| Ours, 3-hop, random-age, mean of 5 seeds | 0.0 | 0.0 | 3.1 |
| Ours, 1-hop, standard, mean of 5 seeds | 0.0 | 60.9 | 58.6 |

This is **context, not a competition**: other weight sharing, other sentence encoding, another embedding size, joint training for one line, and the original authors report choosing the best of 10 runs. We must not write that our model is better. It does show that 1 hop also fails in the original paper.

### Appendices
A. Reproducibility. B. Distractors and integrity checks. C. Complete results and every seed. D. More post-hoc analyses [H]. E. Development study and choice of `H` [D]. F. Error analysis [H]. G. Changes from the proposal. Order approved with the LaTeX foundation; the appendix has **one column**, so that each figure and table stays in its section.

---

## 5. Related-work strategy
**Done on 2026-12-27:** see the [literature review](../research/LITERATURE_REVIEW.md). It adds three very close papers and proposes changes to Sections 2, 4, 8 and 10 of the paper. **Approved on 2026-12-27** and applied here.

### Closest work: read these first
They decide how we may describe our contribution.

| Work | Why it matters | What to check in the paper |
|---|---|---|
| [Sukhbaatar et al., 2015](https://arxiv.org/abs/1503.08895) | Our model. **Section 4.1 already adds random empty memories to regularize `T_A`** | How often the gain is measured, and on which tasks |
| [Levy et al., 2024, ACL](https://aclanthology.org/2024.acl-long.818/) | Separates input length from the type and place of padding in LLMs. Their "duplicate padding" adds no irrelevant text | How close their control is to ours |
| [Kuratov et al., 2024, BABILong](https://arxiv.org/abs/2406.10149) | bAbI facts hidden in long irrelevant text, for LLMs | Do they separate position from content? |
| [Ruoss et al., 2023, ACL](https://aclanthology.org/2023.acl-short.161/) | Random positions in training help length generalization in Transformers | Difference with our random empty ages |
| [Ko et al., 2020, EMNLP](https://aclanthology.org/2020.emnlp-main.84/) | QA models learn the position of answers when training positions are biased. Very close to our anchor finding | How they measure the bias |

### Themes
Target: about 35 references, all read at least in the relevant part. "Checked" means that the title, the authors and the place of publication were found online on 2026-12-27; it does **not** mean that we have read the paper.

| Theme | Checked | Still to search |
|---|---|---|
| **1. Memory networks and bAbI** | [Weston et al., 2015, Memory Networks](https://arxiv.org/abs/1410.3916); [Weston et al., 2015, bAbI](https://arxiv.org/abs/1502.05698); [Kumar et al., 2016](https://proceedings.mlr.press/v48/kumar16.html); [Henaff et al., 2017](https://arxiv.org/abs/1612.03969); [Liu and Perez, 2017](https://aclanthology.org/E17-1001/) | later memory models tested on bAbI; variance between runs on bAbI |
| **2. Distractors, irrelevant context** | [Jia and Liang, 2017](https://aclanthology.org/D17-1215/); [Shi et al., 2023](https://proceedings.mlr.press/v202/shi23a.html); Levy et al., 2024; Kuratov et al., 2024 | distractors in retrieval-based QA; studies that control length |
| **3. Position, time, length** | Ruoss et al., 2023; [Kazemnejad et al., 2023](https://arxiv.org/abs/2305.19466); [Liu et al., 2024, Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/); Ko et al., 2020 | rarely trained absolute positions; temporal encoding in memory models |
| **4. Shortcuts and multi-hop evaluation** | [Geirhos et al., 2020](https://doi.org/10.1038/s42256-020-00257-z); [Kaushik and Lipton, 2018](https://aclanthology.org/D18-1546/) (includes bAbI); [Min et al., 2019](https://aclanthology.org/P19-1416/); [Jiang and Bansal, 2019](https://aclanthology.org/P19-1262/) | known biases of the bAbI generator |
| **5. Attention and method** | [Jain and Wallace, 2019](https://aclanthology.org/N19-1357/); [Wiegreffe and Pinter, 2019](https://aclanthology.org/D19-1002/); [Dror et al., 2018](https://aclanthology.org/P18-1128/); [Reimers and Gurevych, 2017](https://aclanthology.org/D17-1035/); [Bouthillier et al., 2021](https://arxiv.org/abs/2103.03098); [Bethard, 2022](https://arxiv.org/abs/2210.13393); [van Miltenburg et al., 2021](https://aclanthology.org/2021.naacl-main.51/) | Holm (1979) and a bootstrap reference; interventions as a tool for interpretation |

### Procedure
1. **Search:** ACL Anthology, Semantic Scholar, arXiv, Google Scholar. Then follow the references of the five closest papers, backward and forward.
   Search phrases: *"irrelevant context" control length position*; *"temporal encoding" memory network*; *absolute position embeddings unseen positions*; *position bias training distribution question answering*; *bAbI dataset bias shortcut*; *memory network variance seeds bAbI*.
2. **Keep** a paper only if it changes one of our sentences: it did something similar, explains our result, contradicts it, or gives a method we use. Prefer the published version to arXiv.
3. **Read and note** in one table: question, method, main result with its page, relation to us, the sentence it supports. Both authors read the five closest papers.
4. **Look for contradictions on purpose:** is there a paper that already shows our main point? If yes, we say so and reduce our claim.
5. **Bibliography:** entries from the ACL Anthology or the publisher, checked one by one. **No reference and no number from memory.** No quote longer than needed.
6. **Stop** when two new searches in a theme bring nothing that changes a sentence.

**Correction:** `research/PAPERS.md` gave a wrong link for *Gated End-to-End Memory Networks*. The right one is E17-1001. It is corrected.

---

## 6. Rules for the writing phase
1. **Every number comes from a file.** A script writes the results as LaTeX commands, and a test compares them with the CSV files.
2. **Vocabulary by level:** *supported / not supported / inconclusive* for [C]; *we observe* for [E]; *suggests, is consistent with* for [H].
3. "Significant" is used only with its test, and never for P without the interval and the fragility.
4. "Points" for differences, "%" for accuracies.
5. Validation and test numbers are never in the same table without a clear label.
6. American spelling, past tense for what we did, present tense for what the paper shows.
7. The failed prediction, the refuted H3, the inconclusive H5 and the invalid test stay in the **main text**.
8. The frozen protocol, the Lab 09 files and the existing figures are only read.

**Test set, wording:** Lab 01 read the test files to compute descriptive statistics, and no model was run on them before Lab 09. The paper says "first formal test evaluation after the protocol freeze". The post-hoc analyses that came later also use test questions, but they are not a second confirmation.

**Batch 12.6, the text.** Each part is reviewed and approved before the next one starts.

| Part | Sections |
|---|---|
| 12.6A (approved) | 1 Introduction, 2 Related Work |
| 12.6B (approved) | 3 Background, 4 Distractors and the control, 5 Protocol |
| 12.6C (approved) | 6 Confirmatory results, 7 Exploratory results |
| 12.6D (approved) | 8 Post-hoc analysis |
| 12.6E (approved) | 9 Discussion, 10 Limitations, 11 Conclusion |
| 12.6F (approved as complete draft, not submission-ready) | Abstract, appendices |

**Lab 12.9, after the follow-up experiments (approved).** New Section 9, Follow-Up Experiments; Discussion, Limitations and Conclusion are now 10, 11 and 12. New Figures 13 to 16, Table 4, Tables A8 to A12 and Appendix G; the old Table 4 is now Table 5. The page budget below no longer applies: clarity comes first.

**Lab 12.11, editorial review:** main text 25 pages; Figure 16 became Figure A9. See [EDITORIAL_REPORT.md](EDITORIAL_REPORT.md).

Then: check of every number, claim and reference, and reading by both authors.

---

## 7. Format
- **Template:** our own style, [`paper.sty`](../reports/paper/style/paper.sty), with the ACL measures: A4 page, two columns of 7.7 cm, Times 11 pt, captions 10 pt, abstract of at most 200 words. It is **not** the official ACL style. Build: `python reports/paper/build.py`.
- **Page budget measured with filler text:** 11,200 words end on page 20. The team accepts 21 pages for now.
- **"ACL-inspired" is the right word:** real ACL long papers have 8 pages of content. Ours has 19, so it is a course report in this style, not a submission.
- ACL puts a *Limitations* section after the conclusion, outside the page limit. We keep it before the conclusion and count it.

## 8. Decisions of the team
Approved on 2026-12-27: 1, 2 (with 12 figures), 4, and A4 with American spelling (3). **Pending until the authors confirm them:** 5 (author details) and 6 (statement on AI assistance). Open: 7.

| # | Question | Proposal |
|---|---|---|
| 1 | Is the story of Section 1 right, with the central claim marked as exploratory? | yes |
| 2 | 12 figures and 4 tables in the main text? | **approved.** If space becomes an issue: Fig. 11 can move to the appendix |
| 3 | A4 (ACL rule) or US Letter ("American style")? | A4, with American English. Check the course rule |
| 4 | Full numbers of the hypotheses in the appendix, forest plot in the text? | yes |
| 5 | Names, order of the authors, affiliation, supervisor | to be given |
| 6 | What must be declared about tools, including AI assistance? | ask the course, and declare it openly |
| 7 | Public link to the code and results in the paper? | to be decided |
