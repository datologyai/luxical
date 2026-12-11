"""Paired document dataset creation for matching evaluation."""

import logging
import re
from pathlib import Path
from typing import Literal

from blingfire import text_to_sentences, text_to_words
import pandas as pd
from tqdm.auto import tqdm

from embeval._parquet_utils import parquet_fspath

logger = logging.getLogger(__name__)

MIN_HALF_BALANCE_RATIO = 0.25
_NON_LATIN_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।॥。！？؟])\s*")


def _balance_ratio(left: str, right: str) -> float:
    longer = max(len(left), len(right))
    if longer == 0:
        return 0.0
    return min(len(left), len(right)) / longer


def _split_chunks_by_char_midpoint(chunks: list[str], sep: str) -> tuple[str, str]:
    """Choose the chunk boundary closest to the character midpoint."""
    sep_len = len(sep)
    total_len = sum(len(chunk) for chunk in chunks) + sep_len * (len(chunks) - 1)
    target = total_len / 2.0
    best_idx = 1
    best_diff = float("inf")
    running = 0
    for idx in range(len(chunks) - 1):
        running += len(chunks[idx]) + (sep_len if idx > 0 else 0)
        diff = abs(running - target)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx + 1
    return sep.join(chunks[:best_idx]), sep.join(chunks[best_idx:])


def _sentence_chunks(text: str) -> list[str]:
    chunks: list[str] = []
    for raw in text_to_sentences(text).split("\n"):
        for piece in _NON_LATIN_SENTENCE_SPLIT_RE.split(raw):
            cleaned = piece.strip()
            if cleaned:
                chunks.append(cleaned)
    return chunks


def bisect_text_cleanly(text: str) -> tuple[str, str]:
    """Cleanly split a prose document near its character midpoint.

    Splits at the sentence boundary (including Devanagari/CJK/Arabic sentence
    punctuation) closest to the character midpoint. Falls back to line or word
    boundaries when sentence segmentation produces a single chunk or a severely
    imbalanced split.
    """
    candidates: list[tuple[str, str]] = []
    sentences = _sentence_chunks(text)
    if len(sentences) >= 2:
        left, right = _split_chunks_by_char_midpoint(sentences, " ")
        if _balance_ratio(left, right) >= MIN_HALF_BALANCE_RATIO:
            return left, right
        candidates.append((left, right))

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2:
        left, right = _split_chunks_by_char_midpoint(lines, "\n")
        if _balance_ratio(left, right) >= MIN_HALF_BALANCE_RATIO:
            return left, right
        candidates.append((left, right))

    words = [w for w in text_to_words(text).split(" ") if w]
    if len(words) < 2:
        words = text.split()
    if len(words) >= 2:
        left, right = _split_chunks_by_char_midpoint(words, " ")
        candidates.append((left, right))

    if not candidates:
        raise ValueError("One or fewer words not splittable")
    return max(candidates, key=lambda pair: _balance_ratio(pair[0], pair[1]))


def bisect_code_cleanly(text: str) -> tuple[str, str]:
    """Split a code document in half by lines."""
    lines = text.splitlines()
    n_lines = len(lines)
    if n_lines < 2:
        raise ValueError("Code with fewer than 2 lines is not splittable")
    halfway = n_lines // 2
    return "\n".join(lines[:halfway]), "\n".join(lines[halfway:])


def create_paired_document_dataset(
    source_url: str | Path,
    output_url: str | Path,
    split_mode: Literal["natural_language", "code"] = "natural_language",
    n_sampled_docs: int = 50_000,
    random_state: int = 0,
) -> None:
    """Create a paired document dataset from a source parquet.

    Expects source parquet with columns: id, text.
    Writes output parquet with columns: original_document_id, document_id, text.
    *source_url* and *output_url* may be :class:`pathlib.Path` or string paths / URIs.

    split_mode: "natural_language" splits by sentences/words; "code" splits by lines.
    """
    source_path = parquet_fspath(source_url)
    out_path = parquet_fspath(output_url)
    logger.info(f"Reading {source_path}")
    df_source = pd.read_parquet(source_path)
    logger.info(f"Read {len(df_source):,d} rows")
    if len(df_source) < n_sampled_docs:
        raise ValueError(
            f"Source parquet has {len(df_source):,d} rows, "
            f"but n_sampled_docs={n_sampled_docs:,d}."
        )
    logger.info(f"Sampling {n_sampled_docs:,d} rows")
    df_sample = df_source.sample(n_sampled_docs, random_state=random_state)
    logger.info(f"Sampled {len(df_sample):,d} rows")

    bisect_fn = (
        bisect_text_cleanly if split_mode == "natural_language" else bisect_code_cleanly
    )
    skip_on_error = split_mode == "code"
    desc = "Splitting code docs" if split_mode == "code" else "Splitting docs"

    rows = []
    row_iter = df_sample[["id", "text"]].itertuples(index=False)
    for id_val, text in tqdm(row_iter, desc=desc, unit="docs", unit_scale=True):
        try:
            t1, t2 = bisect_fn(str(text))
        except ValueError:
            if skip_on_error:
                continue
            raise
        id_str = str(id_val)
        id1 = f"{id_str}_first_half"
        id2 = f"{id_str}_second_half"
        rows.append(
            {
                "original_document_id": id_str,
                "document_id": id1,
                "text": t1,
            }
        )
        rows.append(
            {
                "original_document_id": id_str,
                "document_id": id2,
                "text": t2,
            }
        )

    df_split = pd.DataFrame(rows)
    logger.info(f"Writing {len(df_split):,d} rows to {out_path}")
    df_split.to_parquet(out_path, index=False)
    logger.info(f"Wrote {len(df_split):,d} rows to {out_path}")
