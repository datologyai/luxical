"""Prepare FineWeb-Edu binary classification task."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from evaluations.common import (
    DEFAULT_SEED,
    FINEWEB_EDU_ANNOTATIONS_REVISION,
    publish_dataset,
    split_supervised_pool,
    task_cache_dir,
    validate_upload_args,
    write_supervised_parquets,
)

logger = logging.getLogger(__name__)

TASK_ID = "fineweb_edu"
SOURCE_LICENSE = "odc-by"
TASK_DIR = Path(__file__).resolve().parent


def build_pool() -> pd.DataFrame:
    # Dataset loading stays inside the download so tests can import this module.
    from datasets import load_dataset

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu-llama3-annotations",
        split="train",
        revision=FINEWEB_EDU_ANNOTATIONS_REVISION,
    )
    frame = dataset.to_pandas()
    scores = frame["score"].to_numpy()
    out = pd.DataFrame(
        {
            "id": [f"fineweb_edu_{i}" for i in range(len(frame))],
            "text": frame["text"].astype(str),
            "target": (scores >= 3).astype(float),
            "score": scores,
        }
    )
    return out


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    pool = build_pool()
    # Stratify on integer score to match the notebook protocol, then drop helper.
    train, validation, test = split_supervised_pool(
        pool,
        seed=DEFAULT_SEED,
        stratify_column="score",
    )
    for part in (train, validation, test):
        part.drop(columns=["score"], inplace=True)
    paths = write_supervised_parquets(cache_dir, train, validation, test)
    publish_dataset(
        upload=upload,
        repo_id=repo_id,
        local_files=paths,
        dataset_json_path=TASK_DIR / "dataset.json",
        task_id=TASK_ID,
        task_type="binary_classification",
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
