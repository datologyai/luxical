"""Prepare Amazon product categorization from description text."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from evaluations.common import (
    AMAZON_METADATA_REVISION,
    DEFAULT_SEED,
    deduplicate_supervised_pool,
    publish_dataset,
    split_supervised_pool,
    task_cache_dir,
    validate_upload_args,
    write_json,
    write_supervised_parquets,
)

logger = logging.getLogger(__name__)

TASK_ID = "amazon_products"
TASK_TYPE = "multiclass_classification"
SOURCE_DATASET = "yufan/amazon2023-item-metadata"
SOURCE_LICENSE = "amazon-reviews-2023"
TASK_DIR = Path(__file__).resolve().parent
AMAZON_CONFIGS = (
    "Video_Games",
    "Industrial_and_Scientific",
    "Beauty_and_Personal_Care",
    "Musical_Instruments",
    "Books",
)
MIN_DESCRIPTION_CHARS = 50
MIN_SURVIVING_ROWS = 5_000
MIN_CATEGORY_COUNT = 2_000
_LOG_EVERY_ROWS = 100_000


class AmazonAuditError(RuntimeError):
    """Too few descriptions survived filtering to publish the task."""


def join_description(value: object) -> str:
    """Join description paragraphs into one string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        for item in value:
            if item is None or (isinstance(item, float) and pd.isna(item)):
                continue
            text = str(item).strip()
            if text:
                parts.append(text)
        return "\n".join(parts).strip()
    return str(value).strip()


def clean_main_category(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"none", "null", "nan"}:
        return None
    return text


def require_min_surviving_rows(n_surviving: int, *, audit: dict[str, Any]) -> None:
    if n_surviving < MIN_SURVIVING_ROWS:
        raise AmazonAuditError(
            "amazon_products audit failed: "
            f"{n_surviving} rows survived description and category filters "
            f"(minimum {MIN_SURVIVING_ROWS}). "
            f"Scanned {audit.get('n_rows_scanned')}, "
            f"short_or_empty={audit.get('n_short_or_empty_description')}, "
            f"missing_category={audit.get('n_missing_main_category')}, "
            f"duplicate_asin={audit.get('n_duplicate_asin')}."
        )


def build_pool() -> tuple[pd.DataFrame, dict[str, Any]]:
    # Hub access stays inside the download so tests can import the helpers.
    from huggingface_hub import hf_hub_download

    rows: list[dict[str, str]] = []
    seen_asins: set[str] = set()
    audit: dict[str, Any] = {
        "min_description_chars": MIN_DESCRIPTION_CHARS,
        "min_surviving_rows": MIN_SURVIVING_ROWS,
        "n_rows_scanned": 0,
        "n_duplicate_asin": 0,
        "n_missing_asin": 0,
        "n_short_or_empty_description": 0,
        "n_missing_main_category": 0,
        "per_config_scanned": {},
        "per_config_surviving": {},
    }
    for config in AMAZON_CONFIGS:
        scanned = 0
        surviving = 0
        # Each config is one JSONL file of product records.
        path = hf_hub_download(
            SOURCE_DATASET,
            f"{config}.jsonl",
            repo_type="dataset",
            revision=AMAZON_METADATA_REVISION,
        )
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                scanned += 1
                audit["n_rows_scanned"] += 1
                if scanned % _LOG_EVERY_ROWS == 0:
                    logger.info(
                        "Scanned %s %s rows (%s kept)",
                        f"{scanned:,}",
                        config,
                        f"{surviving:,}",
                    )
                asin = str(record.get("parent_asin") or "").strip()
                if not asin:
                    audit["n_missing_asin"] += 1
                    continue
                if asin in seen_asins:
                    audit["n_duplicate_asin"] += 1
                    continue
                seen_asins.add(asin)
                description = join_description(record.get("description"))
                if len(description) < MIN_DESCRIPTION_CHARS:
                    audit["n_short_or_empty_description"] += 1
                    continue
                category = clean_main_category(record.get("main_category"))
                if category is None:
                    audit["n_missing_main_category"] += 1
                    continue
                rows.append(
                    {"id": f"amazon_{asin}", "text": description, "target": category}
                )
                surviving += 1
        audit["per_config_scanned"][config] = scanned
        audit["per_config_surviving"][config] = surviving
        logger.info("%s: scanned %s, kept %s", config, f"{scanned:,}", f"{surviving:,}")
    frame = pd.DataFrame(rows, columns=pd.Index(["id", "text", "target"]))
    frame = deduplicate_supervised_pool(frame, is_multilabel=False)
    audit["n_surviving"] = int(len(frame))
    audit["category_counts"] = {
        str(label): int(count)
        for label, count in frame["target"].value_counts().items()
    }
    return frame, audit


def split_stratified(
    pool: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    min_count = MIN_CATEGORY_COUNT
    last_error: ValueError | None = None
    while min_count <= max(MIN_CATEGORY_COUNT, len(pool)):
        counts = pool["target"].value_counts()
        keep = counts[counts >= min_count].index
        filtered = pool[pool["target"].isin(keep)].reset_index(drop=True)
        logger.info(
            "Stratify candidates: %s rows, %s categories with at least %s examples",
            f"{len(filtered):,}",
            int(filtered["target"].nunique()) if len(filtered) else 0,
            min_count,
        )
        n_categories = int(filtered["target"].nunique()) if len(filtered) else 0
        if len(filtered) < MIN_SURVIVING_ROWS or n_categories < 2:
            raise AmazonAuditError(
                "amazon_products audit failed after dropping rare categories: "
                f"{len(filtered)} rows and {n_categories} categories remain "
                f"(minimum {MIN_SURVIVING_ROWS} rows and 2 categories)."
            )
        try:
            return split_supervised_pool(
                filtered,
                seed=DEFAULT_SEED,
                stratify_column="target",
            )
        except ValueError as exc:
            last_error = exc
            logger.warning(
                "Stratified split failed at min_count=%s: %s", min_count, exc
            )
            next_count = min_count * 2
            if next_count == min_count:
                break
            min_count = next_count
    raise RuntimeError(
        "Could not build a stratified amazon_products split"
    ) from last_error


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    pool, audit = build_pool()
    write_json(cache_dir / "audit.json", audit)
    logger.info("Wrote audit to %s", cache_dir / "audit.json")
    require_min_surviving_rows(int(audit["n_surviving"]), audit=audit)
    train, validation, test = split_stratified(pool)
    paths = write_supervised_parquets(cache_dir, train, validation, test)
    publish_dataset(
        upload=upload,
        repo_id=repo_id,
        local_files=paths,
        dataset_json_path=TASK_DIR / "dataset.json",
        task_id=TASK_ID,
        task_type=TASK_TYPE,
        source_license=SOURCE_LICENSE,
    )
    return paths


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--repo-id", default=None)
    args = parser.parse_args(argv)
    prepare(upload=args.upload, repo_id=args.repo_id)


if __name__ == "__main__":
    main()
