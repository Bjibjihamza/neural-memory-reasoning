# Literature review for the paper

**Date:** 2026-12-27. **Status:** review and scientific positioning (Section 6) **approved by the team on 2026-12-27**. This is not paper text. Bibliography: [`references.bib`](references.bib), 36 entries.

## 1. Main result of the review

**The pieces of our method already exist. What we can defend is a precise measurement, not a new method.**

1. **Random-age training is not new.** The original MemN2N paper already does it, with fewer empty ages. We found more precedents in Transformers.
2. **Moving positions without changing the text is not new** (Sinha et al., 2022, for language models).
3. **"Rarely trained positions hurt QA" is not new** (Tao et al., 2023), and neither is **"models learn where answers usually are"** (Ko et al., 2020).
4. We found no paper that **splits the loss caused by distractors into an age part and a content part in a memory network**, seed by seed. We searched for a short time: this is "we found none", not "none exists".

The search added **three papers to the five we had planned**: Sinha et al. (2022), Kiyono et al. (2021) and Tao et al. (2023). They are as close to us as the first five.

## 2. How each paper was read

| Level | Meaning | Papers |
|---|---|---|
| **A** | Main text read, and the appendix parts useful for us | Sukhbaatar 2015, Levy 2024, Ko 2020, Ruoss 2023, Kuratov 2024 (BABILong), Sinha 2022, Tao 2023 (except most of its Section 6.2), Kiyono 2021 (method and main results; not all of its analysis) |
| **B** | Abstract and the passages used here; **not** the whole paper | Weston 2015 (both), Henaff 2017, Kumar 2016, Liu and Perez 2017, Kaushik and Lipton 2018, Tamari 2022, Das 2025, Pavlyshenko 2026, Jia and Liang 2017, Shi 2023, Liu 2024, Kazemnejad 2023, Press 2022, Min 2019, Jiang and Bansal 2019, Chen and Durrett 2019, Jain and Wallace 2019, Wiegreffe and Pinter 2019, Serrano and Smith 2019, Dror 2018, Reimers and Gurevych 2017, Bouthillier 2021, Bethard 2022, van Miltenburg 2021, McCoy 2019 |
| **C** | Only the reference was checked | Geirhos 2020 (reference and abstract), Holm 1979 |

**Before the paper is final, both authors should read the eight level-A papers themselves.** You sign the claims, and a mistake here would be serious. Level B and C papers may only support the sentence given in Section 5.

## 3. The eight closest papers

### 3.1 Sukhbaatar et al. (2015), *End-To-End Memory Networks*
- **What they do:** the model we use. Learned vectors `T_A` and `T_C` give the age of each sentence, counted from the question (§ 4.1).
- **Random noise (RN), § 4.1:** "at training time we can randomly add 10% of empty memories to the stories", to regularize `T_A`. The goal given in the paper is to make the model less dependent on exact times.
- **Their code is more precise than the paper.** In [`train.m`](https://github.com/facebookarchive/MemNN/blob/master/MemN2N-babi-matlab/train.m), lines 30–34, a random number of blanks is drawn for each example, from 0 to 10% of the story length (rounded up). The sentences then get an ordered random subset of the time indices. **The sentences do not change, only their ages: this is the same principle as our `random_empty_ages()`.**
- **Effect they report:** a small gain, larger with 1k examples. Error with and without RN (PE + LS, per-task training): QA2 12.8% → 8.3% and QA3 58.8% → 40.3% with 1k examples; QA2 0.5% → 0.3% and QA3 15.0% → 9.3% with 10k (Tables 1 and 3).
- **What differs from us:**

| | Original RN | Our random-age training |
|---|---|---|
| Number of empty ages | 0 to 10% of the story | 0 to 20, whatever the length |
| Largest number on our data | **1** (QA1), 5 (QA2), 5 (QA3) | 20 |
| Where the empty ages go | random ordered subset of the ages | each one placed at random between sentences |
| Purpose | regularize `T_A`, better accuracy on normal stories | resist longer stories |
| Tested with added sentences | no | yes |

- **Consequence:** our "standard" training is **MemN2N without RN**. The paper must say this in the method and in the limitations. We do not know how much of the age problem the original 10% would remove: **we did not test it**.

### 3.2 Levy et al. (2024), *Same Task, More Tokens*
- **What they do:** same question, inputs of 250 to 3,000 tokens, five LLMs. Three types of padding: copies of the key paragraphs, similar paragraphs, or text from books. Four places for the key paragraphs.
- **Finding:** accuracy falls from 0.92 to 0.68 on average. With copies only, so **without any irrelevant text**, accuracy still falls for all models. They conclude that relevance and length are two different effects (Figure 3).
- **Close to us:** the same question, separate length from content. This is the closest paper for our **central message**.
- **Different:** their control adds tokens. Ours adds nothing: the model reads the clean sentences with other ages. They test finished LLMs from the outside and say that they cannot explain the drop; we can look inside a small model that we trained.

### 3.3 Ko et al. (2020), *Look at the First Sentence*
- **What they do:** BERT, BiDAF and XLNet are trained on SQuAD questions whose answer is always in sentence *k*.
- **Finding:** BERT trained with answers only in the first sentence gets 37.48 F1, against 85.06 with the same number of random examples. Random positions in training help partly (50.49 F1), their bias model helps much more (81.64).
- **Close to us:** the closest paper for our **explanation**: the model learns where the answer usually is.
- **Different:** they create the bias on purpose. In bAbI the bias comes from the generator (our anchor is never older than age 4 in training).

### 3.4 Ruoss et al. (2023), *Randomized Positional Encodings*
- **What they do:** in training, Transformers get an ordered random subset of a larger range of positions (up to 2,048 for sequences of at most 40).
- **Finding:** +12.0 points on average on longer sequences, 15 algorithmic tasks. The order of the positions must be kept.
- **Close to us:** the same idea as RN and as our random ages, at a large scale.
- **Different:** no language, no irrelevant content. The gain depends on the encoding: with **learned** encodings, the type we use, many tasks stay close to chance (Table 1).

### 3.5 Kuratov et al. (2024), *BABILong*
- **What they do:** bAbI facts are hidden inside books, up to millions of tokens.
- **Finding:** most LLMs use only 10 to 20% of the context. Small models trained for the task solve it.
- **Close to us:** same tasks (QA1 to QA3), irrelevant text added.
- **Different:** length, position and content change **together**. Appendix K moves the facts for one model on QA1 and finds the middle hardest, but there is no control without added text. For their recurrent models, they also draw training lengths at random, to avoid fitting one length (Appendix C).

### 3.6 Sinha et al. (2022), *The Curious Case of Absolute Position Embeddings* (new)
- **What they do:** *phase shift*. The same sentence gets positions that start at *k* instead of 0. No text is added.
- **Finding:** performance falls for many models; fine-tuned models get worse when training and test shifts differ, which the authors read as overfitting to positions (§ 1).
- **Close to us:** **the closest paper for our age-shift control.** We must cite it where we define the control.
- **Different:** all their tokens move by the **same** amount. Our gaps are those of real distractors, so they also change the **distances between facts**, and we compare them with the same story including its distractors.

### 3.7 Kiyono et al. (2021), *SHAPE* (new)
- **What they do:** during training, all positions move by one random offset, so that the model learns to ignore absolute positions.
- **Finding:** as good as relative positions in translation, and better than normal positions on long sequences.
- **Close to us:** another earlier form of random-position training. **Different:** one offset for the whole sequence; translation.

### 3.8 Tao et al. (2023), *Random Padding* (new)
- **What they do:** in extractive QA, late positions are updated less often in training. They move a random number of **empty tokens** to the front, so that the text falls on late positions.
- **Finding:** BERT finds answers less well at late positions (57.03 F1 in the last quarter, 65.36 in the first). Random padding helps most when training texts are short and test texts long (for example +1.07 F1 on test for BERT), and on late answers (+3.76).
- **Close to us:** **the closest paper for the whole idea**: QA, learned positions, short training, long test, empty tokens as a remedy.
- **Different:** their explanation is **how often** a position is updated. Our QA1 result points to something else: ages 5 to 9 **are** in the training stories but never carry the answer, and they hurt **more** than ages never seen (X4). This suggests that the role of a position matters, not only its frequency. It is a post-hoc observation on one task.

## 4. Comparison matrix
● yes, ◐ partly, ○ no. "Fixed text" means that positions change while the text stays the same **at test time**.

| Paper | Model | bAbI QA1–3 | Irrelevant content added | Position changed with fixed text | Length and content compared | Random positions in training | Explains through training positions | Looks inside the model |
|---|---|---|---|---|---|---|---|---|
| Sukhbaatar 2015 | MemN2N | ● | ○ | ○ | ○ | ● (10%) | ◐ | ◐ attention examples |
| Ko 2020 | BERT, BiDAF, XLNet | ○ | ○ | ○ | ○ | ● | ● answer position | ● |
| Kiyono 2021 | Transformer | ○ | ○ | ◐ | ○ | ● one offset | ◐ | ● |
| Sinha 2022 | language models | ○ | ○ | ● same shift | ○ | ◐ fixed shifts | ◐ | ○ |
| Ruoss 2023 | Transformer | ○ | ○ | ○ | ○ | ● | ● unseen positions | ● |
| Tao 2023 | BERT and others | ○ | ○ | ○ | ○ | ● empty tokens | ● update counts | ● |
| Levy 2024 | LLMs | ○ | ● | ○ | ● | ○ | ○ | ○ |
| Kuratov 2024 | LLMs, recurrent | ● | ● | ○ | ○ | ◐ random lengths | ○ | ◐ |
| **Ours** | **MemN2N** | **●** | **●** | **● gaps of real distractors** | **● [E]** | **● (0 to 20)** | **● answer position [H]** | **● [H]** |

**How to read it:** every column of ours is filled by at least one earlier paper. Only the **combination** is ours. The two marks [E] and [H] matter: our comparison of length and content is exploratory, and our explanation is post-hoc.

## 5. Synthesis by theme

### Theme 1: memory networks and bAbI
- Memory networks needed time information from the start: [Weston et al. (2015)](https://arxiv.org/abs/1410.3916) found **relative** time more successful than absolute time (§ 3.4).
- MemN2N gives each age its own learned vector. Later models keep a state for entities instead: [EntNet](https://arxiv.org/abs/1612.03969) works on sequences several times longer than in training, on its own synthetic task. [Dynamic Memory Networks](https://proceedings.mlr.press/v48/kumar16.html) also read the facts several times.
- [Gated MemN2N](https://aclanthology.org/E17-1001/) keeps the 10% random noise. So RN was the **normal recipe**, and our standard training without it is unusual.
- Results vary between runs. The MemN2N, Gated MemN2N and EntNet papers all report this problem and keep the best of several runs on bAbI: 10 for MemN2N and EntNet, 100 (1k) or 30 (10k) for Gated MemN2N. We report all five seeds.
- *Sentence it supports:* age vectors are one design choice among several, and training variation is a known problem.

### Theme 2: distractors and irrelevant context
- Irrelevant text hurts readers ([Jia and Liang, 2017](https://aclanthology.org/D17-1215/): 75 to 36 F1 on average for 16 models) and LLMs ([Shi et al., 2023](https://proceedings.mlr.press/v202/shi23a.html)).
- These tests also make the input longer and move the useful facts. Levy et al. (2024) separate the two for LLMs. [Das et al. (2025)](https://arxiv.org/abs/2503.07903) train a memory model without distractor text and test it with long text on bAbI.
- *Sentence it supports:* distractor tests change several things at once.
- **Do not write** that earlier work "ignored" this: Levy et al. did not.

### Theme 3: position and length
- Position changes the accuracy of LLMs even when the text is the same length ([Liu et al., 2024](https://aclanthology.org/2024.tacl-1.9/)).
- Common encodings generalize badly to longer inputs, and no encoding can work better ([Kazemnejad et al., 2023](https://arxiv.org/abs/2305.19466)). [ALiBi](https://arxiv.org/abs/2108.12409) changes the encoding instead of the training.
- Random positions in training help: Sukhbaatar 2015, Kiyono 2021, Ruoss 2023, Tao 2023.
- *Sentence it supports:* sensitivity to positions rarely used in training is known in Transformers; we study the same question for sentence ages in a memory network.

### Theme 4: shortcuts, multi-hop questions and bAbI
- Models use shortcuts of the data ([Geirhos et al., 2020](https://doi.org/10.1038/s42256-020-00257-z); [McCoy et al., 2019](https://aclanthology.org/P19-1334/)), and "multi-hop" questions often need one step ([Min et al., 2019](https://aclanthology.org/P19-1416/); [Jiang and Bansal, 2019](https://aclanthology.org/P19-1262/); [Chen and Durrett, 2019](https://aclanthology.org/N19-1405/)).
- **bAbI has shortcuts too.** [Kaushik and Lipton (2018)](https://aclanthology.org/D18-1546/) give the model a **random question** and still get 53% on QA1, **86% on QA2** and 60% on QA3 (their full model: 100%, 100%, 39%). See the new limitation below.
- [Pavlyshenko and Pavlyshenko (2026)](https://arxiv.org/abs/2612.26432), a recent preprint: on QA1, answering with the last place mentioned is right about 50% of the time. We count 52.7% on our test file.
- [Dyna-bAbI](https://aclanthology.org/2022.starsem-1.9/) shows that models above 99% on bAbI fail on new combinations.
- *Sentence it supports:* high accuracy on clean bAbI does not show the intended reasoning.

### Theme 5: attention and good practice
- Attention weights are weak evidence for an explanation ([Jain and Wallace, 2019](https://aclanthology.org/N19-1357/); [Serrano and Smith, 2019](https://aclanthology.org/P19-1282/)); the answer depends on the definition ([Wiegreffe and Pinter, 2019](https://aclanthology.org/D19-1002/)). This is why we also **change** the ages and measure the answers.
- One seed is not enough ([Reimers and Gurevych, 2017](https://aclanthology.org/D17-1035/)). But [Bethard (2022)](https://arxiv.org/abs/2210.13393) also calls it **risky** to compare systems by changing **only** the seed, and [Bouthillier et al. (2021)](https://arxiv.org/abs/2103.03098) ask to vary the data too. **This criticism applies to us:** our five runs share the same data split and distractors.
- Tests often assume independent observations, and NLP data often are not ([Dror et al., 2018](https://aclanthology.org/P18-1128/)). This supports the decision not to test the 75 comparisons.
- [van Miltenburg et al. (2021)](https://aclanthology.org/2021.naacl-main.51/) separate exploratory and confirmatory work, and describe preregistration with a time stamp on a **public site**. We had a frozen protocol in Git: we say "fixed before the test", not "preregistered".

### What disagrees with our story, or limits it

| Point | Consequence |
|---|---|
| Levy et al.: length hurts LLMs even with only useful text | Agrees in direction. But LLMs are not MemN2N: no common cause can be claimed |
| Levy et al.: the **type** of irrelevant text matters | Our distractors are of one type. "Content costs little" is true for **these** distractors only |
| Ruoss et al.: random learned encodings help on some tasks only | Random ages are not a general remedy |
| Ko et al.: random positions helped much less than their bias model | Our large gain may come from the simplicity of bAbI |
| Original RN was not part of our standard training | The size of our age effect may be smaller with the original recipe |

### New limitations found during this review
- **L18.** Standard training omits the original 10% random noise. L12 lists our other differences, but not this one.
- **L19.** We did not test our models with a random question. We counted that 18% of the QA2 test questions mention only one object, so the question is not needed to choose it. This does not change our comparisons, where the questions are the same on both sides, but it limits the word "reasoning".
- **L20** (extends L2). Our seeds change only the training: one data split, one set of distractors.

Approved, and added to the [inventory](../docs/PAPER_INVENTORY.md).

## 6. Scientific positioning (approved)

**One sentence:**
> In a memory network with learned sentence ages, we compare the drop in accuracy when only the ages change with the further drop when the distractor sentences are added, and we observe that the first is larger when training omits the original random noise (no-RN).

**Contributions we can defend**

| # | Contribution | Status | Always cite with it |
|---|---|---|---|
| 1 | A measurement: an age contrast and a content contrast for the drop under distractors, on three tasks, two trainings and every seed, with the age gaps of the real distractors. They are ordered contrasts, not independent causal effects | control [M]; content part on QA2 (P) [C], fragile; the comparison [E] | Levy 2024, Sinha 2022 |
| 2 | A protocol fixed before the test, with one failed prediction, one inconclusive result and one wrong argument reported | [M] | van Miltenburg 2021 |
| 3 | A post-hoc analysis: the harm depends on where the gap is and on whether an age carried the answer in training, not only on whether it was seen | [H] | Ko 2020, Tao 2023 |

**Not contributions:** random-age training, the idea of moving positions, the discovery that position matters, a new architecture, a new dataset.

**Wording**

| Write | Do not write |
|---|---|
| "extended-RN: following the random noise (RN) of Sukhbaatar et al. (2015), we add up to 20 empty ages instead of 10%"; "no-RN" for our other training | "we propose random-age training" |
| "We adapt the idea of position shifts (Sinha et al., 2022) to the age gaps created by distractors" | "a novel control" |
| "Consistent with position bias in QA (Ko et al., 2020)" | "we discover" |
| "In all five seeds and at every level, the age contrast was larger than the content contrast (exploratory)" | "75 of 75, p < …", "significantly larger" |
| "These distractors", "this model", "these tasks" | "distractors do not matter", "memory networks fail" |

The 75 comparisons share models, questions, stories and nested distractors. They are **not** independent observations, and no test may use them.

**Changes in the approved plan (done)**
1. Section 2 of the paper: Sinha, Kiyono and Tao join the closest work.
2. Section 4.3 cites Sinha et al. and Levy et al. where the control is defined; Section 4.4 opens with the original RN and shows the small table of 3.1.
3. Section 8.3 discusses frequency (Tao et al.) against answer position (Ko et al.).
4. Section 10 receives L18, L19 and L20.
5. The phrase "to our knowledge" is not used, or only for the exact combination in contribution 1.

## 7. Search record
Sources: ACL Anthology, arXiv, PMLR, NeurIPS, MLSys and publisher pages, web search, and the reference lists of the closest papers (this is how Kiyono et al. was found). Topics searched: distractors against length; memory networks with longer stories; learned positions seen rarely; random padding and shifted positions; RN and later work; shortcuts in bAbI; seeds, tests and preregistration.

**Not covered:** Google Scholar and Semantic Scholar citation lists, work not in English, theses. We did not follow all papers that cite MemN2N. A paper that does exactly our measurement could exist.

**Seen, not used:** Geva et al. (2020), cited by Kiyono et al. for random shifts in QA; Li and McClelland (2022), which Ruoss et al. present as a special case of their method; three 2026 preprints on context length found in search results. They need reading before any citation.
