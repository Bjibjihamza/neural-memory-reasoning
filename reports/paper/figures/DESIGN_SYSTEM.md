# Visual identity of the paper

**Date:** 2026-12-27. **Status:** approved by the team on 2026-12-27, with the refinements of Section 9.
Code: [`paperstyle.py`](paperstyle.py) (the rules), [`make_pilots.py`](make_pilots.py) (the pilots). See everything at true size in [`pilots/proof.pdf`](pilots/proof.pdf), **printed at 100%**.

**One idea:** the reader should recognize a model, a condition or an age **in any figure, in color or in gray, without reading the legend again**.

## 1. Size and format

| | Width | Use |
|---|---|---|
| One column | 77 mm | one simple message, at most 2 panels |
| Two columns | 160 mm | comparisons between tasks, diagrams, heatmaps |

- Figures are drawn at their final size. LaTeX uses `\includegraphics{file}` **without** `width=`.
- Height at most 110 mm, so that a figure and its caption leave room for text.
- PDF for the paper, SVG for editing, 300 dpi PNG only as a preview. No image inside the vector files.

## 2. Typography
- **Font:** STIX, a Times-like font that comes with Matplotlib. It goes well with the Times text of the ACL style, and every computer gives the same figure.
- **Sizes:** panel titles 8.5 pt; labels and legends 8 pt; ticks and notes 7.5 pt. Formulas 8.5 to 9 pt. Subscripts are 70% of their formula (5.2 to 6.3 pt).
- **Bold** only for panel letters, row names and the word the reader must see. *Italic* for questions.
- Sentence case, no title above the figure: the caption does this.

## 3. Mathematical notation
The same symbols in figures, equations and text.

| Symbol | Meaning |
|---|---|
| $x_i$, $x_{ij}$ | sentence $i$, its word $j$ |
| $q$, $a$ | question, correct answer |
| $\hat{\mathbf{y}}$, $\hat{a}$ | probability distribution over the vocabulary, predicted answer (its most probable word) |
| $\tau_i$ | **age** of sentence $i$: number of sentences after it (0 = last) |
| $\mathbf{A}, \mathbf{B}, \mathbf{C}$ | word embeddings: input memory, question, output memory. $\mathbf{B}$ is used only for $\mathbf{u}^1$ |
| $\mathbf{T}_A, \mathbf{T}_C$ | age vectors; $\mathbf{T}_A(\tau_i)$ is the vector of age $\tau_i$ |
| $\mathbf{m}_i, \mathbf{c}_i$ | input and output memory of sentence $i$ |
| $\mathbf{u}^k, p_i^k, \mathbf{o}^k$ | state, attention and read-out at hop $k = 1, \dots, K$ |
| $\mathbf{H}, \mathbf{W}$ | matrix between hops, answer matrix |
| $N$ | distractor budget: number of added distractor sentences |
| $\mathrm{Acc}_{\mathrm{clean}}, \mathrm{Acc}_{\mathrm{age}}(N), \mathrm{Acc}_{\mathrm{dist}}(N)$ | accuracy: clean, only ages changed, distractors added |
| $\Delta_{\mathrm{age}}(N) = \mathrm{Acc}_{\mathrm{clean}} - \mathrm{Acc}_{\mathrm{age}}(N)$ | age contrast |
| $\Delta_{\mathrm{content}}(N) = \mathrm{Acc}_{\mathrm{age}}(N) - \mathrm{Acc}_{\mathrm{dist}}(N)$ | content contrast, at the shifted ages |

Bold capitals are matrices, bold small letters are vectors. We use $\tau$ for ages because $a$ is the answer. The two contrasts are **not** independent causal effects.

## 4. Colors with a meaning

| Meaning | Color | Second sign, for gray print |
|---|---|---|
| BoW classifier | `#e0722a` orange | cross |
| 1-hop | `#2e80d8` blue | circle |
| 2-hop | `#b02c68` magenta | square |
| 3-hop | `#4a3aa7` indigo | triangle |
| **Ages** ($\tau$, $\mathbf{T}_A$, $\mathbf{T}_C$, age contrast) | `#00907f` teal | word or symbol, solid fill |
| **Distractor content** (sentences, content contrast) | `#4a4f5a` dark gray | word, hatched fill |
| Attention, 0 to 1 | white to dark gray-blue | value printed in the cell |
| Text, axes, grid | `#1a1a1a`, `#8c8c8c`, `#e3e3e3` | – |

- **More hops, darker color.** Lightness (L*, 0 to 100): 60, 53, 41, 32.
- The project colors keep their families. Orange, blue and magenta changed a little, because the old orange and magenta were too close when lines cross. 3-hop did not change.
- Attention no longer uses purple, the color of 3-hop.
- Teal is **only** for ages. No green or red for "good" and "bad": we write *correct* and *wrong*.

## 5. Lines and markers

| Sign | Meaning |
|---|---|
| Solid line, small filled marker | distractors added |
| Dashed line, larger open marker | age-only control |
| Thin line (0.6 pt instead of 1.3 pt) | task not learned: clean **training** accuracy below 60%, the criterion of the frozen protocol |
| Thin vertical bar | smallest to largest of the 5 seeds; hidden if smaller than the marker |
| ◆ ◇ ▽ | anchor, other supporting fact, older event about the same object |

**Anchor:** the supporting fact about the object, meaning the last time it was taken or dropped. In QA1 it is the only supporting fact.
**Marker offsets:** in the accuracy figure, 1-hop and 2-hop are moved by −0.45 sentence and 3-hop by +0.45, only to separate the markers. The caption says it.

The open marker is larger and behind: when two conditions give the same result, the reader sees a filled marker inside an open one.
**Seeds:** this overview shows their range. The figures about the primary hypothesis and the contrasts (Figs. 4, 5 and 7) must show **every seed**.

**Added for the final collection:**

| Sign | Meaning | Where |
|---|---|---|
| Light indigo `#8d7fe0`, long dashes | 3-hop extended-RN, only when no-RN is in the same panel | recency figures |
| Open and filled triangle | no-RN and extended-RN, one marker per seed | mitigation figure |
| Open, light and filled triangle, all with solid lines | 3-hop with no-RN, original RN and extended-RN: a darker fill means more noise | follow-up figures (13, 16) |
| Black diamond with interval | mean and 95% seed interval | hypothesis and draw figures |
| Teal, filled diamond, solid line / open diamond, dotted line | gap just after / just before the anchor | gap figures |
| Gray band | ages of the anchor in no-RN training (0 to 4) | mechanism figures |
| Short dotted line | predicted minimum effect | hypothesis figures |

## 6. Panels, legends, axes
- Panel labels **(a)**, **(b)** above on the left, followed by a short title.
- Legend without a frame, above the panels, in the order of the models. A direct label is better when there is room.
- Rows and columns have one meaning each: tasks in columns, no-RN and extended-RN in rows.
- Accuracy axes go from 0 to 1. A cut axis is not allowed. Light horizontal grid only.
- Differences are in percentage points (**pp**), accuracies between 0 and 1 on axes.
- A heatmap has a small scale from 0 to 1.

## 7. Status in the caption
The first words are *Confirmatory*, *Exploratory* or *Post-hoc exploratory*, then test or validation, number of questions and of seeds. The status is never shown by a color.

## 8. The pilots

| Pilot | Data | Status |
|---|---|---|
| [1, architecture](pilots/pilot1_architecture.pdf) | none; example QA2-test-0 | method |
| [2, test accuracy](pilots/pilot2_accuracy.pdf) | `experiments/lab09/results_test.csv` | exploratory view of the test results |
| [3, attention](pilots/pilot3_attention.pdf) | (a, b) final model, seed 42, computed again, no training; (c) `experiments/lab10/results/attention_by_kind.csv` | post-hoc, validation |

Pilot 3 uses the selection rule of Lab 10: the first question with 6 to 10 sentences that is right with normal ages and wrong with shifted ages (44 candidates).

**Checked:** size in mm, embedded fonts, no image in the vector files, the 31 curves against `summary.csv`, the two contrasts against `effects.csv`, the heatmap against the Lab 10 figure, color-blind separation of the four models (all pairs), and reading in gray.
**Limit:** in gray, 2-hop and 3-hop are close. The markers and the direct labels separate them, not the shade.

## 9. Refinements asked with the approval

| Request | What was done |
|---|---|
| `B` initializes $\mathbf{u}^1$ only | separate $\mathbf{u}^1$ box, and a loop for the next hops |
| Embedding equations against the code | they agree: sums of word vectors plus the age vector, **no word-position encoding** ([`model.py`](../../../src/memn2n/model.py), protocol). The equations of the figure, computed alone, give the attention and the output of the model |
| Distribution and predicted answer | $\hat{\mathbf{y}}$ and $\hat{a}$ are two symbols and two arrows |
| Learning criterion | the frozen rule replaces a threshold on test accuracy; no curve changed. Learned: 91% to 100% clean training accuracy. Not learned: 35% to 45% |
| BoW in the extended-RN row | written in the panel: it has no sentence ages |
| Aggregation in the attention figure | attention summed by kind of sentence, then averaged over all 1,000 questions; a question without this kind counts as 0 |
