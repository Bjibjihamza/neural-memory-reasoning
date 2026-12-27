# Lab 11: results and statistical analysis

**Status: finished on 2026-12-27.** Notebook with all interpretations: `notebooks/11_results_analysis.ipynb`. No model was loaded or trained. The Lab 09 files were only read.

## Confirmatory: the frozen verdicts, recomputed
A second, independent calculation from the saved predictions gives the same means, intervals, p-values, Holm values and **ten verdicts** as Lab 09.

| ID | Comparison (points) | Predicted | Mean | 95% seeds | 95% stories | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| **P** | content part, 3-hop, QA2 | ≥ 5 | **5.4** | 0.7 to 10.0 | 4.5 to 6.3 | 0.032 (alone) | **supported, fragile** |
| H1a * | 3-hop − 1-hop, clean QA2 | ≥ 20 | 60.7 | 60.3 to 61.1 | 57.3 to 64.1 | < 0.001 | supported |
| H1b * | 3-hop − 1-hop, clean QA3 | ≥ 20 | 52.7 | 47.6 to 57.9 | 49.4 to 56.1 | < 0.001 | supported |
| H2a | total drop, 3-hop, QA2 | ≥ 5 | 28.6 | 22.3 to 35.0 | 26.2 to 31.0 | 0.001 | supported |
| H2b | total drop, 3-hop, QA3 | ≥ 5 | 13.9 | 10.3 to 17.5 | 12.2 to 15.6 | 0.001 | supported |
| H3 | age part, QA1 − QA2 | ≥ 10 | 7.8 | 6.4 to 9.2 | 4.3 to 11.4 | < 0.001 | **not supported** |
| H4a * | random-age gain, QA1 | ≥ 5 | 32.3 | 31.3 to 33.4 | 29.8 to 34.8 | < 0.001 | supported |
| H4b | random-age gain, QA2 | ≥ 5 | 25.2 | 19.0 to 31.4 | 22.8 to 27.7 | 0.001 | supported |
| H4c | random-age gain, QA3 | ≥ 5 | 12.7 | 9.1 to 16.3 | 11.1 to 14.3 | 0.001 | supported |
| H5 | total drop, 2-hop − 3-hop, QA2 | ≥ 5 | 5.4 | −1.7 to 12.6 | 3.9 to 7.0 | 0.102 | **inconclusive** |

\* Confirmation of an effect already seen on development data. The others are predictions.

## Post-hoc: the primary result is fragile
These checks were chosen after the results. They describe P and **do not change its verdict**.

- **Seeds 42 to 46:** 2.3, 1.5, 9.3, 9.3 and 4.5 points. Same direction, very different sizes; three seeds are below the predicted 5.
- **Without one seed:** the interval includes 0 without seed 44, 45 or 46. Without 44 or 45, the mean falls to 4.4.
- **Sign-flip test** (no normal assumption): p = 0.0625, the smallest value possible with 5 seeds. Even H1a cannot do better, so this is a limit of the design.
- **Seeds and stories together** (bootstrap): 2.4 to 8.7. With 5 seeds this interval is too narrow; the paper should keep the Student interval.
- **Never measured:** the variation between distractor draws.

Allowed: *"a small effect of uncertain size, supported by our predefined criteria"*. Not allowed: *"a strong effect"*, *"clearly"*, *"robust"*.

## Files in `results/`
| File | Content | Status |
|---|---|---|
| `main_table` (csv, tex) | Accuracy of all models and conditions, mean ± standard deviation | confirmatory data, exploratory comparisons |
| `hypothesis_table` (csv, tex) | The ten hypotheses | confirmatory |
| `fig11_hypotheses` (svg, pdf) | Forest plot of the ten hypotheses | confirmatory |
| `three_hop_level20_by_seed`, `three_hop_parts_by_seed` (csv) | Each seed of 3-hop | exploratory |
| `posthoc_P_without_one_seed`, `posthoc_sign_flip`, `posthoc_P_three_intervals` (csv) | Sensitivity of P | **post-hoc** |
| `fig11_primary_sensitivity` (svg, pdf) | Sensitivity of P | **post-hoc**, except the two frozen intervals |
