# Lab 09: final results

Test set, opened once on 2026-12-27 after the freeze (protocol frozen at `66c95f6`, runs trained at `a1bee59`). 85 runs planned, **85 completed, 0 failed, none repeated**. Method: [EXPERIMENT_PROTOCOL.md](../../docs/EXPERIMENT_PROTOCOL.md). No setting, hypothesis or rule was changed after the results.

Accuracy in %, mean of 5 seeds. "Points" are percentage points.

## Hypotheses

| ID | Comparison | Predicted | Measured | 95% seeds | 95% stories | Verdict |
|---|---|---|---|---|---|---|
| **P** | content part, 3-hop, QA2, 20 distractors | ≥ 5 | **5.4** | 0.7 to 10.0 | 4.5 to 6.3 | **supported, narrowly** |
| H1a | clean, 3-hop − 1-hop, QA2 | ≥ 20 | 60.7 | 60.3 to 61.1 | 57.3 to 64.1 | supported (confirmation) |
| H1b | clean, 3-hop − 1-hop, QA3 | ≥ 20 | 52.7 | 47.6 to 57.9 | 49.4 to 56.1 | supported (confirmation) |
| H2a | total drop, 3-hop, QA2 | ≥ 5 | 28.6 | 22.3 to 35.0 | 26.2 to 31.0 | supported |
| H2b | total drop, 3-hop, QA3 | ≥ 5 | 13.9 | 10.3 to 17.5 | 12.2 to 15.6 | supported |
| H3 | age part of 3-hop, QA1 − QA2 | ≥ 10 | 7.8 | 6.4 to 9.2 | 4.3 to 11.4 | **not supported** |
| H4a | random-age − standard, 3-hop, QA1 | ≥ 5 | 32.3 | 31.3 to 33.4 | 29.8 to 34.8 | supported (confirmation) |
| H4b | random-age − standard, 3-hop, QA2 | ≥ 5 | 25.2 | 19.0 to 31.4 | 22.8 to 27.7 | supported |
| H4c | random-age − standard, 3-hop, QA3 | ≥ 5 | 12.7 | 9.1 to 16.3 | 11.1 to 14.3 | supported |
| H5 | total drop on QA2, 2-hop − 3-hop | ≥ 5 | 5.4 | −1.7 to 12.6 | 3.9 to 7.0 | **inconclusive** |

Each seed (42 to 46), in points:
- **P:** 2.3, 1.5, 9.3, 9.3, 4.5. p = 0.032. Two seeds are above 9 and three are below the predicted 5: the size is uncertain.
- **H3:** 8.9, 9.0, 7.7, 7.1, 6.4. The difference exists, but it is smaller than predicted.
- **H5:** 7.2, 11.6, 1.7, −2.5, 9.2. One seed goes in the other direction.

## Accuracy

| Task | Training | Model | Clean | 5 | 10 | 20 | Age shift only, 20 |
|---|---|---|---|---|---|---|---|
| QA1 | standard | BoW | 42.8 | 38.0 | 33.2 | 27.9 | no ages |
| QA1 | standard | 1-hop | 100.0 | 79.9 | 67.1 | 62.8 | 68.7 |
| QA1 | standard | 3-hop | 100.0 | 85.9 | 74.2 | 67.1 | 68.9 |
| QA1 | random-age | 1-hop | 100.0 | 100.0 | 100.0 | 97.1 | 99.3 |
| QA1 | random-age | 3-hop | 100.0 | 100.0 | 100.0 | 99.4 | 99.7 |
| QA2 | standard | BoW | 35.2 | 31.8 | 28.8 | 29.6 | no ages |
| QA2 | standard | 1-hop | 39.1 | 35.6 | 30.4 | 29.7 | 39.4 |
| QA2 | standard | 2-hop | 99.7 | 87.2 | 78.4 | 65.7 | 73.7 |
| QA2 | standard | 3-hop | 99.8 | 89.6 | 82.1 | 71.2 | 76.6 |
| QA2 | random-age | 1-hop | 38.2 | 35.1 | 29.8 | 31.2 | 39.5 |
| QA2 | random-age | 2-hop | 99.8 | 99.4 | 98.6 | 94.3 | 96.2 |
| QA2 | random-age | 3-hop | 100.0 | 99.9 | 99.6 | 96.4 | 97.5 |
| QA3 | standard | BoW | 33.9 | 32.7 | 31.7 | 31.3 | no ages |
| QA3 | standard | 1-hop | 41.2 | 39.3 | 39.1 | 34.8 | 41.8 |
| QA3 | standard | 3-hop | 93.9 | 90.8 | 88.3 | 80.0 | 80.5 |
| QA3 | random-age | 1-hop | 40.9 | 41.0 | 40.1 | 35.9 | 42.4 |
| QA3 | random-age | 3-hop | 96.8 | 96.5 | 95.9 | 92.7 | 93.0 |

Standard deviations: `summary.csv`. Every seed: `results_test.csv`.

## Points lost by 3-hop with 20 distractors

| Training | Task | Total | Age part | Content part |
|---|---|---|---|---|
| standard | QA1 | 32.9 | 31.1 | 1.9 |
| standard | QA2 | 28.6 | 23.3 | 5.4 |
| standard | QA3 | 13.9 | 13.4 | 0.5 |
| random-age | QA1 | 0.6 | 0.3 | 0.3 |
| random-age | QA2 | 3.5 | 2.4 | 1.1 |
| random-age | QA3 | 4.1 | 3.9 | 0.3 |

The two parts may interact; they are not an exact physical separation.

## Unexpected findings
1. **Our reason for P and H3 was partly wrong.** We wrote that changed ages should explain little on QA2, because only 1% of its sentences get an age never seen in training. In fact the age part is 23.3 points on QA2, against 5.4 for content. So *never seen* ages cannot be the whole explanation. Rare ages, or changed gaps between sentences, are possible explanations; neither is tested yet (Lab 10).
2. **Content hardly matters for 3-hop on QA3** (0.5 points), although it is the hardest task (exploratory).
3. **The size of the content effect on QA2 depends strongly on the seed** (1.5 to 9.3 points).

## Runs to look at
- No run failed. 35 runs are marked *not converged*: all 15 Bag-of-Words runs and all 20 1-hop runs on QA2 and QA3. All seeds of these models agree, so it is a limit of the models, not bad luck. Their small drops **do not mean robustness**: they start near 40% or below.
- **QA3, 3-hop, standard, seed 43** is weaker: 85.3% clean on the eligible test questions, against 95% to 97% for the other seeds. Its training accuracy (91.4%) is above the 60% limit, so it counts as converged. It stays in every mean.
- The sensitivity table without the non-converged runs changes no verdict, except H1a and H1b, which cannot be computed because no 1-hop run is left.

## Data
| Task | Test questions | Eligible | Stories cut to 50 sentences | Also in training |
|---|---|---|---|---|
| QA1 | 1,000 | 1,000 (100%) | 0 | 13 |
| QA2 | 1,000 | 1,000 (100%) | 6 | 0 |
| QA3 | 1,000 | 959 (95.9%) | 387 | 0 |

- The 41 removed QA3 questions come from longer stories: 107 sentences on average, against 49. QA3 results under-represent long stories.
- 13 QA1 questions appear with exactly the same story in training. This is in the official data; they were kept.
- All integrity checks passed before the first score.

## Limits
- One distractor draw, five seeds, simple distractors about unrelated people, synthetic data.
- P has one test and passes it narrowly. Say "a small content effect, of uncertain size", not "a strong effect".
- H5 does not show that more hops are more robust, and does not show the opposite.
- Levels 5 and 10, 1-hop, Bag-of-Words and all differences not in the hypothesis table are exploratory.

## Files
`results_test.csv` (620 lines, every seed and condition), `hypotheses.csv`, `hypotheses_converged_only.csv`, `summary.csv`, `effects.csv`, `runs.csv`, `training_history.csv`, `data_test.csv`, `figures/`. The checkpoints, predictions, attention weights and logs are only on Hamza's computer, in `outputs/`; `outputs_sha256.txt` lists their checksums.

Check after the analysis: all 620 accuracies recomputed from the saved predictions, 0 differences; attention sums to 1.
