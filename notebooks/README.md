# Notebook conventions

Use notebooks for exploration and visual analysis; move reusable code to `src/memn2n/` so training can run headlessly.

- `01_dataset_exploration.ipynb`: real bAbI QA1–QA3; downloads the archive to `data/raw/`.
- `02_preprocessing_vocabulary.ipynb` to `05_memn2n_onehop_multihop.ipynb`: guided labs on toy data.
- `06_training_pipeline.ipynb`: training on real QA1 data.
- `07_baseline_evaluation.ipynb`: Bag-of-Words vs. 1-hop vs. 3-hop on clean QA1–QA3 (validation data, one seed).
- `08_distractor_generation.ipynb`: 0, 5, 10 or 20 answer-preserving distractors for QA1–QA3 (validation stories).
- `09_controlled_experiments.ipynb`: the 85-run experiment, with development seeds only. It was run before the freeze; the final results are in `experiments/lab09/RESULTS.md`.
- `10_attention_error_analysis.ipynb`: exploratory analysis of the final models, why changed ages hurt. Findings: `experiments/lab10/README.md`.
- `11_results_analysis.ipynb`: final statistics, tables and figures from the saved Lab 09 results. Summary: `experiments/lab11/README.md`.

Lab 12 is listed in [TODO.md](../TODO.md).

Before committing a notebook, clear outputs, remove local file paths/secrets and keep cells reproducible.
