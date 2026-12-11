"""Prepare StackSample multilabel Stack Overflow question tagging."""

from __future__ import annotations

import argparse
import html
import logging
import re
from pathlib import Path

import pandas as pd

from evaluations.common import (
    CACHE_ROOT,
    DEFAULT_SEED,
    as_data_frame,
    as_series,
    publish_dataset,
    split_supervised_pool,
    task_cache_dir,
    validate_upload_args,
    write_supervised_parquets,
)

logger = logging.getLogger(__name__)

MANUAL_STACKOVERFLOW_DIR = CACHE_ROOT / "manual" / "stackoverflow_stacksample"
TASK_ID = "stackoverflow_tags"
TASK_TYPE = "multilabel_classification"
SOURCE_LICENSE = "CC BY-SA 3.0"
QUESTIONS_CSV = "Questions.csv"
TAGS_CSV = "Tags.csv"
CSV_ENCODING = "utf-8"
# StackSample contains CESU-8 encoded emoji (surrogate halves) that are invalid UTF-8.
CSV_ENCODING_ERRORS = "replace"
TOP_K_TAGS = 100
MIN_BODY_CHARS = 50
TASK_DIR = Path(__file__).resolve().parent

BLOCK_BREAK_RE = re.compile(
    r"</?(?:p|pre|br|li|ul|ol|blockquote|h[1-6]|div|hr|tr)\b[^>]*>", re.IGNORECASE
)
TAG_RE = re.compile(r"<[^>]+>")
BLANK_LINES_RE = re.compile(r"\n\s*\n+")
INLINE_SPACE_RE = re.compile(r"[ \t]+\n")


def html_to_text(body: str) -> str:
    """Strip HTML while keeping code blocks and error messages as plain text."""
    text = BLOCK_BREAK_RE.sub("\n", body)
    text = TAG_RE.sub("", text)
    text = html.unescape(text)
    text = INLINE_SPACE_RE.sub("\n", text)
    return BLANK_LINES_RE.sub("\n\n", text).strip()


def build_pool(manual_dir: Path) -> pd.DataFrame:
    questions_path = manual_dir / QUESTIONS_CSV
    tags_path = manual_dir / TAGS_CSV
    for path in (questions_path, tags_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Download StackSample from Kaggle into {manual_dir}."
            )
    logger.info("Reading %s", tags_path)
    tags = pd.read_csv(
        tags_path,
        encoding=CSV_ENCODING,
        encoding_errors=CSV_ENCODING_ERRORS,
        dtype={"Id": "int64", "Tag": "string"},
        # Tags such as "null" and "nan" are real Stack Overflow tags.
        keep_default_na=False,
    )
    top_tags = set(as_series(tags["Tag"]).value_counts().head(TOP_K_TAGS).index)
    tags = as_data_frame(tags[as_series(tags["Tag"]).isin(list(top_tags))])
    targets = tags.groupby("Id")["Tag"].agg(lambda s: sorted(set(s)))

    logger.info("Reading %s", questions_path)
    questions = as_data_frame(
        pd.read_csv(
            questions_path,
            encoding=CSV_ENCODING,
            encoding_errors=CSV_ENCODING_ERRORS,
            usecols=pd.Index(["Id", "Body"]),
            dtype={"Id": "int64", "Body": "string"},
        )
    )
    questions = as_data_frame(
        questions[as_series(questions["Id"]).isin(list(targets.index))]
    )
    questions = questions.dropna(subset=["Body"])
    logger.info("Stripping HTML from %s questions", f"{len(questions):,}")
    text = questions["Body"].map(html_to_text)
    pool = pd.DataFrame(
        {
            "id": "stackoverflow_" + questions["Id"].astype(str),
            "text": text.to_numpy(),
            "target": targets.loc[questions["Id"]].to_numpy(),
        }
    )
    pool = as_data_frame(pool[as_series(pool["text"]).str.len() >= MIN_BODY_CHARS])
    pool = pool.drop_duplicates(subset=["text"]).drop_duplicates(subset=["id"])
    logger.info("Pool size after filtering: %s", f"{len(pool):,}")
    return pool.reset_index(drop=True)


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    pool = build_pool(MANUAL_STACKOVERFLOW_DIR)
    train, validation, test = split_supervised_pool(
        pool, seed=DEFAULT_SEED, stratify_column=None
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
