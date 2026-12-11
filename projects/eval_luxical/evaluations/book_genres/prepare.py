"""Prepare CMU Book Summary multilabel genre classification."""

from __future__ import annotations

import argparse
import json
import logging
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

from evaluations.common import (
    DEFAULT_SEED,
    as_data_frame,
    as_series,
    deduplicate_supervised_pool,
    publish_dataset,
    split_multilabel_stratified,
    task_cache_dir,
    validate_upload_args,
    write_supervised_parquets,
)

logger = logging.getLogger(__name__)

TASK_ID = "book_genres"
TASK_TYPE = "multilabel_classification"
SOURCE_LICENSE = "CC BY-SA 3.0"
SOURCE_URL = "https://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz"
ARCHIVE_NAME = "booksummaries.tar.gz"
SUMMARIES_MEMBER = "booksummaries/booksummaries.txt"
DOWNLOAD_TIMEOUT_SECONDS = 300
# Generic Freebase genres that apply to nearly every book and carry no signal.
EXCLUDED_GENRES = frozenset({"Fiction", "Novel"})
# Keep genres with enough positives for stable per-label training and evaluation.
MIN_GENRE_COUNT = 500
MIN_SUMMARY_CHARS = 200
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
TASK_DIR = Path(__file__).resolve().parent


def ensure_archive(cache_dir: Path) -> Path:
    archive = cache_dir / ARCHIVE_NAME
    if archive.is_file() and archive.stat().st_size > 0:
        return archive
    logger.info("Downloading %s", SOURCE_URL)
    request = urllib.request.Request(
        SOURCE_URL, headers={"User-Agent": "embeval-prepare/1.0"}
    )
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        archive.write_bytes(response.read())
    return archive


def read_summaries(archive: Path) -> pd.DataFrame:
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.extractfile(SUMMARIES_MEMBER)
        if member is None:
            raise FileNotFoundError(f"{SUMMARIES_MEMBER} missing from {archive}")
        lines = member.read().decode("utf-8").splitlines()
    rows: list[dict[str, object]] = []
    for line in lines:
        fields = line.split("\t")
        if len(fields) != 7:
            continue
        wiki_id, _, _, _, _, genres_json, summary = fields
        genres = list(json.loads(genres_json).values()) if genres_json else []
        rows.append(
            {
                "id": f"book_genres_{wiki_id}",
                "text": " ".join(summary.split()),
                "genres": [g for g in genres if g not in EXCLUDED_GENRES],
            }
        )
    return pd.DataFrame(rows)


def build_pool(archive: Path) -> pd.DataFrame:
    frame = as_data_frame(read_summaries(archive))
    frame = as_data_frame(
        frame[as_series(frame["text"]).str.len() >= MIN_SUMMARY_CHARS]
    )
    counts = Counter(g for genres in frame["genres"] for g in genres)
    kept_genres = {g for g, c in counts.items() if c >= MIN_GENRE_COUNT}
    logger.info(
        "Keeping %d genres with >= %d books: %s",
        len(kept_genres),
        MIN_GENRE_COUNT,
        sorted(kept_genres),
    )
    frame = as_data_frame(
        frame.assign(
            target=as_series(frame["genres"]).map(
                lambda gs: sorted(set(gs) & kept_genres)
            )
        )
    )
    frame = as_data_frame(frame[as_series(frame["target"]).map(len) > 0])
    frame = frame.drop_duplicates(subset=["id"])
    frame = deduplicate_supervised_pool(
        as_data_frame(frame[["id", "text", "target"]]), is_multilabel=True
    )
    logger.info("Pool size after filtering: %s", f"{len(frame):,}")
    return frame


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    pool = build_pool(ensure_archive(cache_dir))
    train, validation, test = split_multilabel_stratified(
        pool, fractions=SPLIT_FRACTIONS, seed=DEFAULT_SEED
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
