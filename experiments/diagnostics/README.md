# Diagnostics

Development studies on **training and validation data only**. They explain choices and problems; they are not the final experiments. All settings are in the scripts.

| Study | Script | Data | Figure |
|---|---|---|---|
| **Age shift.** On QA1, most of the accuracy drop appears when sentences only change age, without any distractor | `age_shift.py`, `plot_age_shift.py` | `results/age_shift_qa1.csv` (3 seeds) | `figures/fig_age_shift_diagnostic` |
| **Convergence.** Which settings make the models learn QA2 and QA3 | `convergence.py` | `results/convergence.csv` (132 runs) | — |
| **2-hop check.** Does a model between 1 and 3 hops learn clean QA2 and QA3? (ADR-017) | `convergence.py` | `results/two_hop_dev.csv` (6 runs) | — |
| **Lab 07 comparison.** Three models on clean stories, seed 42, older settings (Adam 0.001, no `H`) | `notebooks/07_baseline_evaluation.ipynb` | `lab07/lab07_validation_seed42.csv` | `lab07/fig07_*` |
| **Lab 08 distractors.** Length, support depth, positions, and the age control for one model | `notebooks/08_distractor_generation.ipynb` | `lab08/lab08_distractor_statistics.csv` | `lab08/fig08_*` |

- `age_shift.py` was first run with a temporary generator, then again with the final one in `src/memn2n/distractors.py`: the results are identical. `plot_age_shift.py` only needs the CSV.
- `convergence.csv` was made with a first version of `convergence.py`. Two runs repeated with the current script gave identical values. Six more runs with `H` started at the identity matrix also learned QA2; the script does not offer this option, so they are not in the file.

**Proposed caption for the age-shift figure.** QA1 validation accuracy (1,000 questions) when 0 to 20 distractors are added (solid lines), or when each sentence only receives the age it would have in the longer story (dashed lines). Left: standard clean training. Right: clean training with 0 to 20 random empty ages. Lines show the mean and bands the range over 3 seeds. Diagnostic study.
