"""Prepare 10-way natural language identification from FineWiki passages."""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from blingfire import text_to_sentences

from evaluations.common import (
    DEFAULT_SEED,
    FINEWIKI_REVISION,
    deduplicate_supervised_pool,
    iter_hf_parquet_row_groups,
    publish_dataset,
    split_grouped_supervised_pool,
    task_cache_dir,
    validate_upload_args,
    write_supervised_parquets,
)

logger = logging.getLogger(__name__)

TASK_ID = "language_id"
TASK_TYPE = "multiclass_classification"
SOURCE_DATASET = "HuggingFaceFW/finewiki"
SOURCE_REVISION = FINEWIKI_REVISION
SOURCE_LICENSE = "CC BY-SA 4.0"
SOURCE_COLUMNS = ["id", "text"]
SAMPLES_PER_LANGUAGE = 50_000
MIN_PASSAGE_CHARS = 500
PASSAGE_MAX_CHARS = 4_000
MAX_PASSAGES_PER_ARTICLE = 8
MIN_LETTER_CHARS = 300
GROUP_COLUMN = "article_id"
LANGUAGE_WORKERS = 4
TASK_DIR = Path(__file__).resolve().parent

# Config name, display label stored in `target`. No Other class.
LANGUAGES: tuple[tuple[str, str], ...] = (
    ("en", "English"),
    ("zh", "Chinese"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("ar", "Arabic"),
    ("ru", "Russian"),
    ("pt", "Portuguese"),
    ("de", "German"),
    ("hi", "Hindi"),
    ("ja", "Japanese"),
)

_HEADING_RE = re.compile(r"^#{1,6}\s+")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_OUTPUT_COLUMNS = ["id", "text", "target"]


def _normalize_paragraph(paragraph: str) -> str:
    lines: list[str] = []
    for raw_line in paragraph.splitlines():
        line = raw_line.strip()
        if not line or _HEADING_RE.match(line):
            continue
        line = _BARE_URL_RE.sub(" ", line)
        line = _MD_LINK_RE.sub(r"\1", line)
        line = _MULTISPACE_RE.sub(" ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def _hard_wrap(text: str, limit: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    parts: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for word in words:
        extra = len(word) if not buf else len(word) + 1
        if buf and buf_len + extra > limit:
            parts.append(" ".join(buf))
            buf = [word]
            buf_len = len(word)
        else:
            buf.append(word)
            buf_len += extra
    if buf:
        parts.append(" ".join(buf))
    return parts


def _split_oversized(paragraph: str) -> list[str]:
    if len(paragraph) <= PASSAGE_MAX_CHARS:
        return [paragraph]
    chunks = [
        chunk.strip()
        for chunk in text_to_sentences(paragraph).split("\n")
        if chunk.strip()
    ]
    if len(chunks) < 2:
        return _hard_wrap(paragraph, PASSAGE_MAX_CHARS)
    packed: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for chunk in chunks:
        extra = len(chunk) if not buf else len(chunk) + 1
        if buf and buf_len + extra > PASSAGE_MAX_CHARS:
            packed.append(" ".join(buf))
            buf = [chunk]
            buf_len = len(chunk)
        else:
            buf.append(chunk)
            buf_len += extra
    if buf:
        packed.append(" ".join(buf))
    pieces: list[str] = []
    for part in packed:
        if len(part) <= PASSAGE_MAX_CHARS:
            pieces.append(part)
        else:
            pieces.extend(_hard_wrap(part, PASSAGE_MAX_CHARS))
    return pieces


def passage_is_substantial(text: str) -> bool:
    length = len(text)
    if length < MIN_PASSAGE_CHARS or length > PASSAGE_MAX_CHARS:
        return False
    letters = sum(char.isalpha() for char in text)
    if letters < MIN_LETTER_CHARS:
        return False
    if sum(char.isdigit() for char in text) > letters:
        return False
    return True


def extract_passages(text: str) -> list[str]:
    """Pull substantial prose passages out of one FineWiki markdown article."""
    paragraphs = [
        normalized
        for part in re.split(r"\n\s*\n", text)
        if (normalized := _normalize_paragraph(part))
    ]
    pieces: list[str] = []
    for paragraph in paragraphs:
        pieces.extend(_split_oversized(paragraph))

    passages: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        passage = "\n\n".join(buf).strip()
        buf = []
        buf_len = 0
        if len(passages) < MAX_PASSAGES_PER_ARTICLE and passage_is_substantial(passage):
            passages.append(passage)

    for piece in pieces:
        if len(passages) >= MAX_PASSAGES_PER_ARTICLE:
            break
        additional = len(piece) if not buf else 2 + len(piece)
        if buf and buf_len + additional > PASSAGE_MAX_CHARS:
            flush()
            if len(passages) >= MAX_PASSAGES_PER_ARTICLE:
                break
        buf.append(piece)
        buf_len += len(piece) if len(buf) == 1 else 2 + len(piece)
    if len(passages) < MAX_PASSAGES_PER_ARTICLE:
        flush()
    return passages


def collect_language(
    config: str,
    display: str,
    filenames: list[str],
    out_path: Path,
    *,
    samples_per_language: int = SAMPLES_PER_LANGUAGE,
) -> Path:
    """Stream one wiki edition until the passage quota is filled."""
    if out_path.exists():
        existing_rows = len(pd.read_parquet(out_path, columns=["id"]))
        if existing_rows >= samples_per_language:
            logger.info("Reusing %s %s passages", f"{existing_rows:,}", display)
            return out_path
    if not filenames:
        raise FileNotFoundError(f"No FineWiki parquet files for config {config}")

    rows: list[dict[str, str]] = []
    seen_articles: set[str] = set()
    seen_hashes: set[str] = set()
    for table in iter_hf_parquet_row_groups(
        SOURCE_DATASET,
        filenames,
        columns=SOURCE_COLUMNS,
        seed=DEFAULT_SEED,
        revision=SOURCE_REVISION,
    ):
        ids = table.column("id").to_pylist()
        texts = table.column("text").to_pylist()
        for article_id, text in zip(ids, texts, strict=True):
            article_id = str(article_id or "")
            if not article_id or article_id in seen_articles:
                continue
            seen_articles.add(article_id)
            for passage_index, passage in enumerate(extract_passages(str(text or ""))):
                digest = hashlib.sha1(passage.encode("utf-8")).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                rows.append(
                    {
                        "id": f"{article_id}#p{passage_index}",
                        "text": passage,
                        "target": display,
                        GROUP_COLUMN: article_id,
                    }
                )
                if len(rows) >= samples_per_language:
                    break
            if len(rows) >= samples_per_language:
                break
        logger.info(
            "%s: kept %s passages from %s articles",
            display,
            f"{len(rows):,}",
            f"{len(seen_articles):,}",
        )
        if len(rows) >= samples_per_language:
            break

    if len(rows) < samples_per_language:
        raise RuntimeError(
            f"{display} ({config}) yielded {len(rows):,} passages from "
            f"{len(seen_articles):,} articles; needed {samples_per_language:,}."
        )
    frame = pd.DataFrame(rows[:samples_per_language])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    logger.info("Wrote %s %s passages to %s", f"{len(frame):,}", display, out_path)
    return out_path


def build_pool(cache_dir: Path) -> pd.DataFrame:
    from huggingface_hub import HfApi

    repo_files = HfApi().list_repo_files(
        SOURCE_DATASET, repo_type="dataset", revision=SOURCE_REVISION
    )
    partial_dir = cache_dir / "by_language"
    partial_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=LANGUAGE_WORKERS) as executor:
        futures = {
            executor.submit(
                collect_language,
                config,
                display,
                sorted(
                    filename
                    for filename in repo_files
                    if filename.startswith(f"data/{config}wiki/")
                    and filename.endswith(".parquet")
                ),
                partial_dir / f"{config}.parquet",
            ): display
            for config, display in LANGUAGES
        }
        for future in as_completed(futures):
            display = futures[future]
            paths[display] = future.result()
            logger.info("Finished collection for %s", display)
    frames = [
        pd.read_parquet(paths[display]).iloc[:SAMPLES_PER_LANGUAGE]
        for _, display in LANGUAGES
    ]
    pool = pd.concat(frames, ignore_index=True)
    if pool["id"].duplicated().any():
        raise ValueError("Passage ids are not unique across languages")
    pool = deduplicate_supervised_pool(pool, is_multilabel=False)
    logger.info(
        "Language pool has %s rows across %s articles",
        f"{len(pool):,}",
        f"{pool[GROUP_COLUMN].nunique():,}",
    )
    return pool


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    pool = build_pool(cache_dir)
    train, validation, test = split_grouped_supervised_pool(
        pool,
        group_column=GROUP_COLUMN,
        seed=DEFAULT_SEED,
    )
    splits: list[pd.DataFrame] = []
    for name, part in ("train", train), ("validation", validation), ("test", test):
        trimmed = part.loc[:, _OUTPUT_COLUMNS].reset_index(drop=True)
        logger.info(
            "%s rows=%s class_counts=%s",
            name,
            f"{len(trimmed):,}",
            trimmed["target"].value_counts().to_dict(),
        )
        splits.append(trimmed)
    train, validation, test = splits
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
