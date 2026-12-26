# Research decision log

| ID | Decision | Rationale | Revisit if |
|---|---|---|---|
| ADR-001 | Use MemN2N from the 2015 paper, no pretrained weights | Learn architecture and attention from scratch | Implementation cannot train within deadline |
| ADR-002 | bAbI English QA1–QA3 (originally `en-valid-10k-*`; replaced by ADR-012) | One/two/three supporting-fact tasks | Data format/access differs from documentation |
| ADR-003 | Compare 1 vs 3 memory hops with 0/5/10/20 distractors | Controlled architecture × robustness experiment | Training budget requires reduced grid |
| ADR-004 | Git + Markdown + notebooks + reusable Python modules | Lightweight shared research system | Tooling becomes a blocker |
| ADR-005 | No full datasets/model checkpoints in Git | Keep repository compact and avoid accidental data leakage | A reproducible artifact store is later selected |
| ADR-006 | No custom dashboard or MLflow initially | Preserve time for model implementation | Manual run tracking becomes unmanageable |
| ADR-007 | MemN2N memory: the 50 most recent clean sentences **plus** the `N` distractors, 70 slots at most | Paper's limit of 50, without distractors pushing facts out | A supporting fact or a distractor is lost |
| ADR-008 | Distractors: movement sentences about **unrelated people** only, uniform positions, nested levels, distractor seed 42 | The answer cannot change, and levels are paired | Harder distractors are studied, as a separate experiment |
| ADR-009 | Questions with no unrelated person are removed from **every** level, including 0. Coverage and selection bias are always reported | Paired conditions need identical questions | Another safe distractor type covers them |
| ADR-010 | **Standard clean training is the reference condition.** Random empty ages in training are a **separate robustness intervention**, never mixed with it | The intervention changes training, so its effect must be measured, not assumed | — |
| ADR-011 | Every distractor result is reported next to the **age-shift control** | Adding sentences also changes sentence ages | Temporal encoding is removed or redesigned |
| ADR-012 | Dataset version `en-10k`, 1,800 / 200 stories, split by story, seed 42. The proposal and configs were corrected | `en-valid-10k` is not in our archive | — |
| ADR-013 | `H` matrix **on** for both the 1-hop and 3-hop models: `u = H u + o`, one `H` shared by all hops | Part of the paper's hop-shared design; needed to learn QA2 in our runs | — |
| ADR-014 | Paper's SGD recipe for **all** models: learning rate 0.01, halved every 25 epochs, 60 epochs, batch 32, summed loss, gradient norm limited to 40 | Best and most stable recipe in the convergence study | — |
| ADR-015 | Temporal encoding on, output over the whole vocabulary, Bag-of-Words design of Lab 07 | As in the paper and Labs 05–07 | — |
| ADR-016 | **5 seeds (42 to 46), no restarts, no selection between seeds.** Every run is reported, failed runs included. The epoch with the lowest clean validation loss is kept | Keeping only the best runs would hide real variation | — |
| ADR-017 | Add **2-hop on QA2 only**, as a secondary condition, with standard and random-age training: 10 more runs, **85 in total** | Two models that both solve clean QA2, so their robustness can be compared | 2-hop fails on clean QA2 in the final runs |
| ADR-018 | Two random generators: weights and batches with the training seed, random ages with the training seed + 1000 | Standard and random-age runs with the same seed see the same batches | — |

ADR-007 to ADR-018 were approved by the team on 2026-12-26. Exact values: `configs/` and [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md). Add an entry whenever a research or engineering choice materially changes.

## Evidence for the approved decisions

### Memory (ADR-007)
The approval asked us to verify that nothing is truncated. The precise result, on training and validation data:

| Task | Clean stories cut to 50 sentences | Supporting facts lost | Distractors lost (validation) |
|---|---|---|---|
| QA1 | 0% | 0 | 0 |
| QA2 | 0.1% of training, 0.3% of validation | 0 | 0 |
| QA3 | **41.5%** of training and of validation | 0 | 0 |

So **no needed fact is ever lost, but long QA3 stories are cut**. Only older sentences are dropped, and the cut is the same at every level, so the levels stay comparable. The rule-based reader still answers every cut validation question. It fails on 11 of 3,731 cut QA3 training questions, where the remaining sentences no longer say where a person is. The report must state this. The test set must pass the same check in Lab 09 before any model is evaluated.

### Coverage and selection bias (ADR-009)

| Task | Validation coverage | Training stories, same rule |
|---|---|---|
| QA1 | 1000 / 1000 (100%) | 100% |
| QA2 | 1000 / 1000 (100%) | 99.97% |
| QA3 | **965 / 1000 (96.5%)** | 95.1% |

| QA3 validation | Kept (965) | Removed (35) |
|---|---|---|
| Average story length | 48.8 sentences | 117.5 sentences |
| Average distance to the oldest supporting fact | 8.9 | 7.7 |
| Longer than 50 sentences | 40% | 91% |

- The removal is **not random**: coverage is 100% up to 25 sentences, 99% for 26–50, 97% for 51–100 and **75% above 100**. In long stories, everybody ends up touching the object.
- The removed questions are not farther from their supporting facts.
- Consequence: QA3 results describe questions with an unrelated person, and under-represent very long stories. Comparisons between levels and between models are not biased, because they use the same questions.
- Report the clean accuracy on the 965 eligible questions, and also on all 1,000, so that the reader sees the effect of the removal.

### Sentence ages (ADR-010, ADR-011)
QA1 training stories have at most 10 sentences, so the age vectors for ages 10 and above are never trained. With 20 distractors, 63% of the original QA1 sentences get such an age (20% in QA3, 1% in QA2). The control gives each sentence its new age **without adding any sentence**.

QA1 validation, 1,000 questions, mean of 3 seeds (42, 43, 44), Lab 07 settings (no `H`, Adam 0.001), 15 epochs:

| Training | Model | Condition | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Standard | 1-hop | age shift only | 1.000 | 0.806 | 0.689 | 0.621 |
| Standard | 1-hop | distractors | 1.000 | 0.746 | 0.607 | 0.571 |
| Standard | 3-hop | age shift only | 1.000 | 0.790 | 0.682 | 0.624 |
| Standard | 3-hop | distractors | 1.000 | 0.759 | 0.628 | 0.593 |
| Random ages | 1-hop | age shift only | 1.000 | 1.000 | 0.999 | 0.978 |
| Random ages | 1-hop | distractors | 1.000 | 1.000 | 0.999 | 0.950 |
| Random ages | 3-hop | age shift only | 1.000 | 0.999 | 0.998 | 0.977 |
| Random ages | 3-hop | distractors | 1.000 | 0.999 | 0.998 | 0.943 |

**Most of the QA1 drop appears without any distractor.** Limits: one task, validation data, one distractor seed. It is not known yet if QA2 and QA3, whose training stories are longer, behave the same way. Data, script and figure: `experiments/diagnostics/`.

## Former proposals
P-01 became ADR-012. P-02, P-04 and P-07 became ADR-015. P-03 became ADR-014. P-05, P-08 and P-09 became ADR-007 to ADR-011. P-06 became ADR-013. P-10 became ADR-016. Notebooks 05 to 08 keep the settings they were run with, for example Adam and no `H` in Lab 07; the approved settings apply to Lab 09.

P-11 became ADR-017 and P-12 became ADR-018. No decision is waiting, except the hypotheses, the primary comparison and the rule for 5 seeds (see the freeze checklist).

### 2-hop on QA2 (ADR-017)
1-hop does not learn clean QA2 or QA3 (about 0.40), and a model that already fails cannot show a meaningful loss. Clean validation accuracy of 2-hop with the approved recipe, development seeds 11, 12, 13: QA2 0.99, 0.99, 0.99; QA3 0.85, 0.86, **0.39**. So 2-hop is added only where it learns reliably. Data: `experiments/diagnostics/results/two_hop_dev.csv`.

### Convergence study (ADR-013, ADR-014, ADR-016)
132 development runs on **clean** stories, training and validation data only, d = 32, memory 50. Seeds 1–6 for the search, new seeds 11–14 to confirm. "Learned" means more than 55% validation accuracy at the selected epoch.

**3-hop model**

| Task | `H` | Optimizer | Epochs | Learned | Validation accuracy: mean (min–max) |
|---|---|---|---|---|---|
| QA2 | no | Adam 0.005 | 40 | 0 / 6 | 0.39 (0.38–0.41) |
| QA2 | no | paper's SGD | 60 | 0 / 3 | 0.39 (0.38–0.39) |
| QA2 | yes | Adam 0.003 | 40 | 6 / 6 | 0.99 (0.99–0.99) |
| QA2 | yes | Adam 0.01 | 40 | 6 / 6 | 0.94 (0.93–0.96), unstable at the end |
| QA2 | yes | **paper's SGD** | 40 or 60 | **10 / 10** | **0.99 (0.98–0.99)** |
| QA3 | no | paper's SGD | 60 | 3 / 3 | 0.93 (0.88–0.96) |
| QA3 | yes | Adam 0.003 | 60 | 6 / 6 | 0.89 (0.82–0.95) |
| QA3 | yes | Adam 0.005, clipped | 60 | 5 / 6 | 0.79 (0.40–0.93) |
| QA3 | yes | **paper's SGD** | 60 | **10 / 10** | **0.94 (0.85–0.96)** |

**All models, recommended recipe, 60 epochs**

| Task | Bag-of-Words | 1-hop with `H` | 3-hop with `H` | 3-hop with `H`, random ages |
|---|---|---|---|---|
| QA1 | 0.40 | 1.00 | 1.00 | 1.00 |
| QA2 | 0.31 | 0.40 | 0.99 | 1.00 |
| QA3 | 0.35 | 0.42 | 0.94 | 0.96 |

Three seeds per cell, except 3-hop on QA2 (4) and QA3 (10, and 6 with random ages).

- **`H` is needed for QA2** in all our runs. On QA3 it is not: with the paper's SGD, 3-hop also learns without it.
- **1-hop does not learn QA2 or QA3** with either optimizer tried (SGD, and Adam 0.003), so its low score is not specific to the 3-hop recipe.
- Bag-of-Words scores the same with SGD and Adam (within 1.5 points), so the shared recipe does not penalize the baseline.
- One of the 10 QA3 runs stopped at 0.85 instead of about 0.96. Reporting every seed shows this variation; keeping only the best runs would hide it.
- Correction: the earlier notes said that `H` was not reliable. Those runs used other settings: Adam at 0.001 or 0.003 with a memory table of 50 or 68 slots, and one of three QA2 seeds stayed stuck.

The recipe was chosen on validation data, so these scores are optimistic. They are **not experimental results**. Data and script: `experiments/diagnostics/`.

Position encoding was reviewed and left out: in QA1–QA3, word order inside a sentence carries almost no information needed for the answer.
