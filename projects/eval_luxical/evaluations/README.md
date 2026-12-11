# evaluations

`embeval.tasks` scores embedding parquets you already have. An evaluation is the named dataset those parquets come from: a small package that downloads or streams a source, writes standardized text splits into a local cache, and records how to reproduce that preparation.

## Layout

Each evaluation is a package at `evaluations/<task_id>/`.

- `README.md` is the dataset card: what the task tests, where the text came from, and how the splits are built.
- `prepare.py` builds the cached text splits and writes `dataset.json`.
- `run_baselines.py` fits text baselines on that cache and writes `baselines.json`.
- `dataset.json` is checked in next to `prepare.py`. Its `repo_id` field is the Hugging Face dataset, `revision` is the commit to download, and `files` names the parquets.
- `baselines.json` records the checked-in baseline metrics.

Shared helpers live in `evaluations/common.py`. Prepared parquets are written under `~/.cache/embeval_tasks/<task_id>/` and are not committed.

## Create an evaluation

1. Add `evaluations/<task_id>/` with `prepare.py` and `run_baselines.py`.
2. Build a frame with columns `id`, `text`, and `target`.
3. Call `split_supervised_pool`, then `write_supervised_parquets`. A pool of 500,000 rows or more is capped at 400,000 train, 50,000 validation, and 50,000 test. A smaller pool keeps every row and splits 80/10/10. Pass `chronological=True` with a `date_column` when the split must follow time. Pass `split_grouped_supervised_pool` when rows that share an id must stay in the same split.
4. Commit `dataset.json` in the task package. Call `upload_private_dataset` to publish the parquets; it writes the Hugging Face `repo_id` and `revision` into that file. `revision` null means the parquets are not published yet.
5. In `run_baselines.py`, read the cached splits, fit the baselines, and write `baselines.json` with `write_json`. Classification tasks record a TF-IDF linear model and a FastText model. FastText shuffles the training file, then starts at one epoch and doubles the budget while validation improves, up to 32 epochs, and records the epoch it kept. Multilabel micro-F1 and macro-F1 use one probability cutoff, the 0.01-grid value that maximizes validation micro-F1. The epoch budget is chosen on that validation micro-F1. Precision at 3 ranks scores and does not use that cutoff. It needs the `fasttext` extra (`uv sync --extra fasttext`).

`iter_hf_parquet_row_groups` streams row groups from a remote Hugging Face parquet dataset when the source is too large to download first.

## Use an evaluation

To build the deterministic splits locally from the pinned public sources, run from `projects/eval_luxical`:

```bash
uv run python -m evaluations.<task_id>.prepare
uv run python -m evaluations.<task_id>.run_baselines
```

Prepared parquets are written under `~/.cache/embeval_tasks/<task_id>/`. Pass `--seeds` (and optionally `--output`) to fit stochastic baselines across multiple random seeds and record per-seed runs plus summary spread statistics without overwriting the checked-in single-seed `baselines.json`:

```bash
uv run python -m evaluations.<task_id>.run_baselines --seeds 42 43 44 --output baselines_multiseed.json
```

Embed the cached texts with the model you are scoring, then pass the embedding parquets to the matching function in `embeval.tasks`.

### Optional Hugging Face Hub mirror

If you mirror prepared splits to your own Hugging Face Hub dataset (via `--upload --repo-id <org>/<dataset>`), `dataset.json` records `repo_id`, `revision`, and `files`, and `download_prepared_dataset` can fetch that pinned revision into `~/.cache/embeval_tasks/<task_id>/`:

```python
from evaluations.common import download_prepared_dataset

paths = download_prepared_dataset("evaluations/<task_id>/dataset.json")
```
