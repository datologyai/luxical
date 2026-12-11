"""Prepare arXiv primary-category classification from abstracts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from evaluations.common import (
    ARXIV_METADATA_REVISION,
    DEFAULT_SEED,
    as_data_frame,
    as_series,
    deduplicate_supervised_pool,
    publish_dataset,
    split_supervised_pool,
    task_cache_dir,
    validate_upload_args,
    write_supervised_parquets,
)

logger = logging.getLogger(__name__)

TASK_ID = "arxiv_subject"
TASK_TYPE = "multiclass_classification"
SOURCE_DATASET = "librarian-bots/arxiv-metadata-snapshot"
# Abstracts are covered by per-paper licenses; arXiv metadata itself is CC0.
SOURCE_LICENSE = "CC0 1.0 (metadata); per-paper abstract licenses"
SOURCE_COLUMNS = ["id", "categories", "abstract", "versions"]
TOP_K_CATEGORIES = 40
MIN_ABSTRACT_CHARS = 200
VERSION_DATE_FORMAT = "%a, %d %b %Y %H:%M:%S %Z"
TASK_DIR = Path(__file__).resolve().parent


def _read_shard(path: Path) -> pd.DataFrame:
    table = pq.read_table(path, columns=SOURCE_COLUMNS)
    frame = table.to_pandas()
    # The first listed category is arXiv's primary category.
    primary = frame["categories"].fillna("").str.split().str[0]
    first_created = frame["versions"].map(
        lambda versions: versions[0]["created"]
        if versions is not None and len(versions)
        else None
    )
    return pd.DataFrame(
        {
            "id": "arxiv_" + frame["id"].astype(str),
            "text": frame["abstract"].fillna("").map(lambda s: " ".join(s.split())),
            "target": primary,
            "submitted": pd.to_datetime(
                first_created, format=VERSION_DATE_FORMAT, errors="coerce", utc=True
            ),
        }
    )


def build_pool() -> pd.DataFrame:
    # Hub access stays inside the download so tests can import the helpers.
    from huggingface_hub import HfApi, hf_hub_download

    # The snapshot is a directory of parquet shards on the Hub.
    files = sorted(
        name
        for name in HfApi().list_repo_files(
            SOURCE_DATASET, repo_type="dataset", revision=ARXIV_METADATA_REVISION
        )
        if name.endswith(".parquet")
    )
    shards = [
        Path(
            hf_hub_download(
                SOURCE_DATASET,
                name,
                repo_type="dataset",
                revision=ARXIV_METADATA_REVISION,
            )
        )
        for name in files
    ]
    frame = as_data_frame(
        pd.concat([_read_shard(path) for path in shards], ignore_index=True)
    )
    logger.info("Read %s arXiv records", f"{len(frame):,}")
    frame = as_data_frame(
        frame[
            as_series(frame["target"]).notna()
            & as_series(frame["submitted"]).notna()
            & (as_series(frame["text"]).str.len() >= MIN_ABSTRACT_CHARS)
        ]
    )
    frame = frame.drop_duplicates(subset=["id"])
    frame = deduplicate_supervised_pool(frame, is_multilabel=False)
    top_categories = as_series(frame["target"]).value_counts().head(TOP_K_CATEGORIES)
    logger.info("Top %d categories: %s", TOP_K_CATEGORIES, top_categories.to_dict())
    frame = as_data_frame(
        frame[as_series(frame["target"]).isin(list(top_categories.index))]
    )
    frame = as_data_frame(frame[["id", "text", "target"]]).reset_index(drop=True)
    logger.info("Pool size after filtering: %s", f"{len(frame):,}")
    return frame


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    pool = build_pool()
    train, validation, test = split_supervised_pool(
        pool, seed=DEFAULT_SEED, stratify_column="target"
    )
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
