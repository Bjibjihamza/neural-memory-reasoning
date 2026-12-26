# Data workspace

`raw/`, `processed/` and `distractors/` are ignored by Git (except placeholder `.gitkeep` files).

## Data acquisition plan
Dataset: https://huggingface.co/datasets/facebook/babi_qa  
Configurations: `en-valid-10k-qa1`, `en-valid-10k-qa2`, `en-valid-10k-qa3`.  
License: CC BY 3.0, attribution required.

## What the labs use today
Lab 01 downloads the original archive `babi_tasks_1-20_v1-2.tar.gz` to `raw/`, and `src/memn2n/data.py` reads its `en-10k` folder. Each task has 2,000 training stories (split 1,800 / 200 by story, seed 42) and 200 test stories, with 5 questions per story.

This archive has no `en-valid-10k` folder, so the validation split is ours and not the official one. See P-01 in [DECISIONS.md](../docs/DECISIONS.md). Keep the test split isolated.
