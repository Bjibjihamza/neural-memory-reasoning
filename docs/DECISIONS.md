# Research decision log

| ID | Decision | Rationale | Revisit if |
|---|---|---|---|
| ADR-001 | Use MemN2N from the 2015 paper, no pretrained weights | Learn architecture and attention from scratch | Implementation cannot train within deadline |
| ADR-002 | bAbI English QA1–QA3 (`en-valid-10k-*`) | One/two/three supporting-fact tasks with official splits | Data format/access differs from documentation |
| ADR-003 | Compare 1 vs 3 memory hops with 0/5/10/20 distractors | Controlled architecture × robustness experiment | Training budget requires reduced grid |
| ADR-004 | Git + Markdown + notebooks + reusable Python modules | Lightweight shared research system | Tooling becomes a blocker |
| ADR-005 | No full datasets/model checkpoints in Git | Keep repository compact and avoid accidental data leakage | A reproducible artifact store is later selected |
| ADR-006 | No custom dashboard or MLflow initially | Preserve time for model implementation | Manual run tracking becomes unmanageable |

Add an entry whenever a research or engineering choice materially changes.

## Proposed — waiting for team approval (2026-12-26)

Labs 06 and 07 use the provisional choices so that they can run. Nothing here is final before Lab 09.

| ID | Question | Provisional choice | Recommendation |
|---|---|---|---|
| P-01 | Dataset: `en-valid-10k` (proposal, configs) or `en-10k` (labs)? | `en-10k`, 1,800 / 200 stories, split seed 42 | Keep `en-10k` and correct the proposal and configs. `en-valid-10k` is not in our archive, and the Hugging Face repository only offers a loading script, which recent `datasets` versions no longer run. |
| P-02 | Temporal encoding? | On, shared by all hops | Keep. Without it, QA1 validation stays near 65%. |
| P-03 | Optimizer? The protocol names none. | Adam, learning rate 0.001, batch 32 | Same optimizer for all models; tune the learning rate on validation (0.003 looked better than 0.001 on QA2 and QA3). The paper uses SGD (0.01, halved every 25 epochs, summed loss, gradient norm limited to 40). |
| P-04 | Output classes: whole vocabulary or a separate answer list? | Whole vocabulary, as in Lab 05 and the paper | Keep, and correct the "separate answer vocabulary" line in `DATASET_EXPERIMENTAL_DESIGN.md`. |
| P-05 | Memory size, and sentence ages never seen in training? | Lab 06: longest clean story. Lab 07: the same, but at most the 50 most recent sentences (paper) | Decide before Lab 08. See below. |
| P-06 | Add the paper's `H` matrix, `u = H u + o`? | Available, **off** by default | Turn it on for **both** the 1-hop and 3-hop models, together with a restart rule. See below. |
| P-07 | Bag-of-Words design? | One embedding table, masked mean of story words and of question words, joined, one linear layer, no bias: `3 V d` parameters | Keep. Same inputs, vocabulary, optimizer and epochs as MemN2N. No hidden layer, so it cannot learn interactions between story and question words; say so in the report. |

**P-05.** The longest QA3 story has 320 sentences. The paper keeps the 50 most recent; in the QA1–QA3 `en-10k` data this drops no supporting fact, but 20 distractors could push one out. Also, QA1 training only uses ages 0–9. With 20 distractors, ages go up to 29, whose vectors `T_A` and `T_C` were never trained. An accuracy drop could then come from untrained positions and not from distraction. The paper's random empty memories during training are one possible remedy.

**P-06.** With hop-shared weights, the paper multiplies the state by a learned matrix `H` at each hop. Lab 05 left it out. `MemN2N(hop_matrix=True)` now adds it; the default is still the Lab 05 model.

Development checks, 3 hops, d = 32, **validation** data, temporary scripts. **Not experimental results.**

| Task | `H` | Memory | Learning rate | Seed | Epochs | Validation accuracy |
|---|---|---|---|---|---|---|
| QA2 | no | 68 | 0.003 | 42 / 43 | 50 / 25 | about 38%, never learns |
| QA2 | yes | 68 | 0.003 | 42, 43, 44 | 50, 25, 25 | about 99% |
| QA2 | yes | 50 | 0.003 | 43, 44 | 25 | 99%, 97% |
| QA2 | yes | 50 | 0.003 | **42** | 25 | **about 36%, stuck** |
| QA2 | yes | 50 | 0.001 | 42 | 30 | about 35%, stuck |
| QA3 | no | 50 | 0.001 | 42 | 20 | about 40% |
| QA3 | yes | 50 | 0.003 | 42 | 50 | about 82% (starts learning at epoch 13) |
| QA3 | yes | 50 | 0.01 | 42 | 40 | up to 78%, then unstable |

- In these checks, our hop-shared 3-hop model never learned QA2 without `H`. **With `H`, it can, but not with every seed.** The accuracy stays flat for several epochs and then jumps, or never does.
- The paper's linear start (no attention softmax for the first 10 epochs) did not fix this: with `H` and memory 50, QA2 reached 96–98% with seeds 43 and 44, but 46% with seed 42. QA3 stayed near 40% after 25 epochs with seeds 42 and 43.
- The paper's other scheme (adjacent weight sharing) with linear start also reached 97% on QA2 (one seed, memory 68), but there a 3-hop model has more parameters than a 1-hop one.
- 1-hop with `H` stayed near 38% on QA2 and 40% on QA3.
- The paper reports the same variance. It trains 10 times from different random starts and keeps the run with the lowest **training** error.

**To decide before Lab 09:** use `H` or not, the learning rate (0.003 works better than 0.001 here), the number of epochs, and a restart rule that is the same for all models. Without such a rule, the 3-seed mean would mix "learned" and "stuck" runs.

Position encoding was reviewed and left out: in QA1–QA3, word order inside a sentence carries almost no information needed for the answer.
