"""Run TF-IDF and FastText baselines for Amazon product categories."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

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

TASK_ID = "amazon_products"
TASK_DIR = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    seeds, output_path = parse_baseline_args(__doc__, TASK_DIR / "baselines.json", argv)
    cache_dir = task_cache_dir(TASK_ID)
    train, validation, test = load_supervised_splits(cache_dir)
    tfidf = TfidfConfig()

    def fit_tfidf(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        metrics = run_multiclass_tfidf_logistic(
            train, validation, test, config=tfidf, sgd_seed=seed
        )
        return logistic_tfidf_config(len(train), tfidf), metrics

    def fit_fasttext(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        fit = run_multiclass_fasttext(
            train, validation, test, config=replace(DEFAULT_FASTTEXT, seed=seed)
        )
        return fasttext_config(fit.config), fit.metrics

    tfidf_block = run_seeded_baseline(
        seeds, deterministic=not uses_epoch_sgd(len(train)), fit_seed=fit_tfidf
    )
    fasttext_block = run_seeded_baseline(
        seeds, deterministic=False, fit_seed=fit_fasttext
    )
    write_json(
        output_path,
        baselines_payload(
            TASK_ID,
            seeds,
            {"tfidf_logistic": tfidf_block, "fasttext": fasttext_block},
        ),
    )
    logger.info("Wrote TF-IDF baselines: %s", tfidf_block)
    logger.info("Wrote FastText baselines: %s", fasttext_block)


if __name__ == "__main__":
    main()
