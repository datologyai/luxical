"""Run TF-IDF and FastText baselines for Stack Overflow tags."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from evaluations.common import task_cache_dir, write_json
from evaluations.fasttext_baseline import (
    DEFAULT_MULTILABEL_FASTTEXT,
    multilabel_fasttext_config,
    run_multilabel_fasttext,
)
from evaluations.text_baselines import (
    TfidfConfig,
    baselines_payload,
    load_supervised_splits,
    multilabel_tfidf_config,
    parse_baseline_args,
    run_multilabel_tfidf_logistic,
    run_seeded_baseline,
)

logger = logging.getLogger(__name__)

TASK_ID = "stackoverflow_tags"
TASK_DIR = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    seeds, output_path = parse_baseline_args(__doc__, TASK_DIR / "baselines.json", argv)
    cache_dir = task_cache_dir(TASK_ID)
    train, validation, test = load_supervised_splits(cache_dir)
    tfidf = TfidfConfig()

    def fit_tfidf(_seed: int) -> tuple[dict[str, object], dict[str, float]]:
        metrics = run_multilabel_tfidf_logistic(train, validation, test, config=tfidf)
        return multilabel_tfidf_config(tfidf), metrics

    def fit_fasttext(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        fit = run_multilabel_fasttext(
            train,
            validation,
            test,
            config=replace(DEFAULT_MULTILABEL_FASTTEXT, seed=seed),
        )
        return multilabel_fasttext_config(fit.config), fit.metrics

    tfidf_block = run_seeded_baseline(seeds, deterministic=True, fit_seed=fit_tfidf)
    fasttext_block = run_seeded_baseline(
        seeds, deterministic=False, fit_seed=fit_fasttext
    )
    write_json(
        output_path,
        baselines_payload(
            TASK_ID,
            seeds,
            {"tfidf_logistic_ovr": tfidf_block, "fasttext": fasttext_block},
        ),
    )
    logger.info("Wrote TF-IDF baselines: %s", tfidf_block)
    logger.info("Wrote FastText baselines: %s", fasttext_block)


if __name__ == "__main__":
    main()
