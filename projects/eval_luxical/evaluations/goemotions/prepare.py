"""Prepare GoEmotions multilabel emotion classification with cleaned stratified splits."""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from evaluations.common import (
    DEFAULT_SEED,
    GO_EMOTIONS_REVISION,
    as_data_frame,
    as_series,
    deduplicate_supervised_pool,
    publish_dataset,
    split_multilabel_stratified,
    task_cache_dir,
    validate_upload_args,
    write_supervised_parquets,
)

if TYPE_CHECKING:
    from datasets.dataset_dict import DatasetDict

logger = logging.getLogger(__name__)

TASK_ID = "goemotions"
TASK_TYPE = "multilabel_classification"
SOURCE_LICENSE = "CC BY 4.0"
SOURCE_DATASET = "google-research-datasets/go_emotions"
SOURCE_CONFIG = "simplified"
OFFICIAL_SPLITS = ("train", "validation", "test")
MIN_TEXT_CHARS = 30
MIN_LABEL_COUNT = 1_000
SPLIT_FRACTIONS = (0.7, 0.15, 0.15)
# Fallback names when the simplified release exposes 28 indicator columns.
EMOTION_COLUMNS = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)
TASK_DIR = Path(__file__).resolve().parent


def _split_frame(
    dataset: DatasetDict, split: str, names: list[str] | None
) -> pd.DataFrame:
    ids: list[str] = []
    texts: list[str] = []
    targets: list[list[str]] = []
    for index, example in enumerate(dataset[split]):
        text = str(example.get("text") or "").strip()
        if not text:
            continue
        raw_id = example.get("id")
        ids.append(str(raw_id) if raw_id else f"goemotions_{split}_{index}")
        texts.append(text)

        # Simplified config stores class ids. The raw config stores one column per emotion.
        if "labels" in example and names is not None:
            row_labels: list[str] = []
            for label in example["labels"] or []:
                if isinstance(label, str):
                    row_labels.append(label)
                else:
                    row_labels.append(names[int(label)])
        else:
            row_labels = [
                name for name in EMOTION_COLUMNS if int(example.get(name, 0)) == 1
            ]
        targets.append(row_labels)

    # Repeated source ids get a suffix so the supervised id column stays unique.
    seen: dict[str, int] = {}
    unique: list[str] = []
    for raw_id in ids:
        count = seen.get(raw_id, 0)
        seen[raw_id] = count + 1
        unique.append(raw_id if count == 0 else f"{raw_id}_{count}")
    return pd.DataFrame({"id": unique, "text": texts, "target": targets})


def build_splits(cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Dataset loading stays inside the download so tests can import this module.
    from datasets import load_dataset
    from datasets.dataset_dict import DatasetDict

    dataset = load_dataset(
        SOURCE_DATASET,
        SOURCE_CONFIG,
        cache_dir=str(cache_dir / "hf"),
        revision=GO_EMOTIONS_REVISION,
    )
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected a DatasetDict, got {type(dataset).__name__}")
    missing = [split for split in OFFICIAL_SPLITS if split not in dataset]
    if missing:
        raise ValueError(
            f"{SOURCE_DATASET} config {SOURCE_CONFIG!r} is missing splits {missing}. "
            f"Found {list(dataset)}."
        )
    # Class names live on the labels feature when the config stores ids.
    label_feature = dataset["train"].features.get("labels")
    inner = getattr(label_feature, "feature", None)
    raw_names = getattr(inner, "names", None)
    names = [str(name) for name in raw_names] if raw_names else None
    logger.info("Emotion label names: %s", names or list(EMOTION_COLUMNS))
    pool = pd.concat(
        [_split_frame(dataset, split, names) for split in OFFICIAL_SPLITS],
        ignore_index=True,
    )
    # Re-deduplicate ids across the combined splits.
    seen: dict[str, int] = {}
    unique_ids: list[str] = []
    for raw_id in pool["id"].astype(str).tolist():
        count = seen.get(raw_id, 0)
        seen[raw_id] = count + 1
        unique_ids.append(raw_id if count == 0 else f"{raw_id}_{count}")
    pool["id"] = unique_ids

    pool = as_data_frame(pool[as_series(pool["text"]).str.len() >= MIN_TEXT_CHARS])
    pool = deduplicate_supervised_pool(pool, is_multilabel=True)

    counts = Counter(label for labels in pool["target"] for label in labels)
    kept_labels = {label for label, count in counts.items() if count >= MIN_LABEL_COUNT}
    logger.info(
        "Keeping %d emotions with >= %d examples: %s",
        len(kept_labels),
        MIN_LABEL_COUNT,
        sorted(kept_labels),
    )
    pool = as_data_frame(
        pool.assign(
            target=as_series(pool["target"]).map(
                lambda labels: sorted(set(labels) & kept_labels)
            )
        )
    )
    pool = as_data_frame(pool[as_series(pool["target"]).map(len) > 0]).reset_index(
        drop=True
    )
    logger.info("GoEmotions cleaned pool size: %s", f"{len(pool):,}")
    return split_multilabel_stratified(
        pool, fractions=SPLIT_FRACTIONS, seed=DEFAULT_SEED
    )


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    train, validation, test = build_splits(cache_dir)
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
