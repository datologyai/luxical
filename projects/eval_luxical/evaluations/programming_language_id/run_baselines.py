"""TF-IDF and FastText baselines for programming language identification."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pandas as pd

from evaluations.common import task_cache_dir, write_json
from evaluations.fasttext_baseline import (
    DEFAULT_FASTTEXT,
    fasttext_config,
    run_multiclass_fasttext,
)
from evaluations.text_baselines import (
    TfidfConfig,
    baselines_payload,
    load_supervised_splits,
    logistic_tfidf_config,
    parse_baseline_args,
    run_multiclass_tfidf_logistic,
    run_seeded_baseline,
    uses_epoch_sgd,
)

logger = logging.getLogger(__name__)

TASK_ID = "programming_language_id"
TASK_DIR = Path(__file__).resolve().parent

WORD_TFIDF = TfidfConfig()
CHAR_TFIDF = TfidfConfig(analyzer="char", ngram_range=(3, 5))
# Full-train char (3, 5) TF-IDF was killed after ~40 minutes on the language task.
CHAR_MAX_TRAIN = 50_000


def _stratified_sample(frame: pd.DataFrame, n_rows: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n_rows:
        return frame
    parts: list[pd.DataFrame] = []
    for _, group in frame.groupby("target", sort=False):
        take = max(1, int(round(n_rows * len(group) / len(frame))))
        take = min(take, len(group))
        parts.append(group.sample(n=take, random_state=seed))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) > n_rows:
        sampled = sampled.sample(n=n_rows, random_state=seed)
    return sampled.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    seeds, output_path = parse_baseline_args(__doc__, TASK_DIR / "baselines.json", argv)
    cache_dir = task_cache_dir(TASK_ID)
    train, validation, test = load_supervised_splits(cache_dir)
    logger.info(
        "Baseline pool train=%s validation=%s test=%s",
        f"{len(train):,}",
        f"{len(validation):,}",
        f"{len(test):,}",
    )

    def fit_word_tfidf(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        logger.info("Fitting word_tfidf_logistic (seed=%d)", seed)
        metrics = run_multiclass_tfidf_logistic(
            train, validation, test, config=WORD_TFIDF, sgd_seed=seed
        )
        return logistic_tfidf_config(len(train), WORD_TFIDF), metrics

    def fit_char_tfidf(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        char_train = _stratified_sample(train, CHAR_MAX_TRAIN, seed)
        logger.info(
            "Fitting char_ngram_tfidf_logistic (seed=%d, subsample=%s)",
            seed,
            f"{len(char_train):,}",
        )
        metrics = run_multiclass_tfidf_logistic(
            char_train, validation, test, config=CHAR_TFIDF, sgd_seed=seed
        )
        config_payload = logistic_tfidf_config(len(char_train), CHAR_TFIDF)
        config_payload["train_subsample"] = CHAR_MAX_TRAIN
        config_payload["train_subsample_strategy"] = "stratified"
        return config_payload, metrics

    def fit_fasttext(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        logger.info("Fitting fasttext (seed=%d)", seed)
        fit = run_multiclass_fasttext(
            train, validation, test, config=replace(DEFAULT_FASTTEXT, seed=seed)
        )
        return fasttext_config(fit.config), fit.metrics

    baselines: dict[str, dict[str, object]] = {
        "word_tfidf_logistic": run_seeded_baseline(
            seeds,
            deterministic=not uses_epoch_sgd(len(train)),
            fit_seed=fit_word_tfidf,
        ),
        "char_ngram_tfidf_logistic": run_seeded_baseline(
            seeds,
            deterministic=len(train) <= CHAR_MAX_TRAIN
            and not uses_epoch_sgd(len(train)),
            fit_seed=fit_char_tfidf,
        ),
        "fasttext": run_seeded_baseline(
            seeds,
            deterministic=False,
            fit_seed=fit_fasttext,
        ),
    }
    write_json(output_path, baselines_payload(TASK_ID, seeds, baselines))


if __name__ == "__main__":
    main()
