# When Does Neural Memory Fail?

**Author of the article:** Hamza Bjibji  
**Origin:** group project of the course CS 351, Natural Language Processing. Original project members: Hamza Bjibji and Elbouk Abderrahimane  
**DOI:** article [10.5281/zenodo.25701679](https://doi.org/10.5281/zenodo.25701679), reproducibility package [10.5281/zenodo.25701730](https://doi.org/10.5281/zenodo.25701730)  
**Explorer:** [memnet.bjibjihamza.tech](https://memnet.bjibjihamza.tech), interactive companion of the article ([code](https://github.com/Bjibjihamza/neural-memory-explorer))  
**Status:** article version 1.0, published on Zenodo on 2026-12-28 ([PDF](reports/article/article_twocolumn.pdf), [supplement](reports/article/supplement.pdf)), preprint, not peer reviewed; [audit](docs/PAPER_AUDIT.md) done; final experiment finished ([results](experiments/lab09/RESULTS.md)), exploratory analysis in [Lab 10](experiments/lab10/README.md).

> **Research question:** How does the number of memory hops affect multi-fact question answering as distracting facts are added?

## Start here

1. **[Current status](docs/STATUS.md)** — what is completed, what is next.
2. **[Task board](docs/PROJECT_BOARD.md)** — bite-size tasks and acceptance criteria.
3. **[Windows setup](docs/SETUP_WINDOWS.md)** — Git, Python, VS Code, uv, PyTorch and CUDA checks.
4. **[Literature](research/PAPERS.md)** — primary paper, benchmark, reading plan.
5. **[Experiment protocol](docs/EXPERIMENT_PROTOCOL.md)** — how to compare models without leakage.

## Quick start (once Python, uv, Git are installed)

```powershell
cd neural-memory-reasoning
uv sync --extra dev
uv run python -m memn2n doctor
uv run python -m memn2n inspect-fixture
uv run pytest -q
```

A real GPU-enabled PyTorch installation is **not** part of the lightweight workstation bootstrap. Follow the [CUDA notes](docs/SETUP_WINDOWS.md) when starting the modeling phase. If `uv` is unavailable, use Python venv/pip as documented.

## Repository layout

| Directory | Purpose |
|---|---|
| `artifact/` | Reproducibility package: verify the paper from the saved models and predictions |
| `research/` | Papers, literature notes and architecture notes |
| `docs/` | Roadmap, status, project board, decisions, reproducibility protocol |
| `data/` | Downloaded/prepared bAbI data (ignored by Git) |
| `notebooks/` | Exploration and research notebooks |
| `src/memn2n/` | bAbI data pipeline, distractor generator, MemN2N model, training and evaluation loops, figure style |
| `experiments/diagnostics/` | Development studies kept for the paper: data, scripts, figure |
| `experiments/lab09/` | Final experiment: commands, results and figures |
| `experiments/lab10/` | Exploratory analysis: attention, sentence ages, errors |
| `experiments/lab11/` | Final statistics, tables and figures |
| `experiments/lab12_followup/` | Follow-up experiments: original random noise, new distractor draws, random questions |
| `configs/` | Experimental settings (frozen) |
| `tests/` | Offline fixture and unit tests |
| `outputs/` | Checkpoints, metrics and figures (ignored by Git) |
| `reports/` | The article and its supplement (`article/`), long working version with tables and checks (`paper/`, `public/`), proposal, conceptual figures |

## What exists so far

- **Done:** bAbI exploration, Bag-of-Words baseline, real-data pipeline, 1-hop / 3-hop MemN2N model, tests, notebooks for Labs 01–11, the 85 final runs and their [results](experiments/lab09/RESULTS.md).
- **Done:** the [follow-up experiments](experiments/lab12_followup/RESULTS.md) and the [reproducibility package](artifact/README.md).
- **Done:** the article and the package are published on Zenodo; the [interactive Explorer](https://memnet.bjibjihamza.tech) is online.
- **Next:** the CS 351 academic report (Lab 14), not started.
- **Decisions:** see [DECISIONS.md](docs/DECISIONS.md). The protocol was frozen on 2026-12-26, before the final runs.

## License
Original code: [MIT](LICENSE). Original models, results, figures and texts: CC BY 4.0. Third-party material keeps its license: see [LICENSES.md](LICENSES.md). To cite: [CITATION.cff](CITATION.cff).

The bAbI benchmark is publicly available under CC BY 3.0: <https://huggingface.co/datasets/facebook/babi_qa>. Cite the dataset and original paper in all reports. Generated files and downloaded literature should stay outside the normal Git commit history.
