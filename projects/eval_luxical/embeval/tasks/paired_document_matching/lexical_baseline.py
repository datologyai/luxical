"""Hashed character n-gram baseline for paired document matching.

Each document half is represented by the character substrings it contains,
and matching is nearest-neighbor search over those vectors.

The substrings are every contiguous run of 3, 4, and 5 characters. Text is
lowercased first, and counting uses the first 4,000 characters of each half.
Hashing assigns each substring to one of 8,192 dimensions. The value in a
dimension is how many substrings hashed there, so different substrings can
collide and add to the same count. The vector keeps those counts and accepts
the collisions.

Smoothed inverse document frequency then rescales each dimension by how many
halves have a nonzero count in that bin. The weight is computed after hashing,
on the collided dimension, not on each character n-gram: substrings that land
in the same bin share one weight. Those dimension weights are uneven enough
that the rescaling still improves matching quality by a wide margin over the
raw counts. Each vector is L2-normalized after the rescaling. Nearest neighbors
are the other halves with the highest cosine similarity, which is the dot
product of these normalized vectors. Every half is a query against the other
halves, and a hit is the true partner falling inside the requested depth.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from luxical.misc_utils import normalize_inplace
from numpy.typing import NDArray
from tqdm.auto import tqdm

from embeval._parquet_utils import (
    parquet_fspath,
    read_parquet_schema,
    validate_string_column_schema,
)
from embeval.tasks.paired_document_matching.eval import (
    DEFAULT_MATCHING_DEPTHS,
    get_partner_indices,
)

logger = logging.getLogger(__name__)

CHAR_NGRAM_RANGE = (3, 5)
# Fixed-width hashed char n-grams densify into a BLAS-friendly matrix so 50k
# half matching finishes in minutes instead of hours.
HASH_N_FEATURES = 8_192
MAX_CHARS_PER_DOC = 4_000
LEXICAL_MATCHING_BATCH_SIZE = 4_096
_FNV_OFFSET_BASIS = np.uint64(14695981039346656037)
_FNV_PRIME = np.uint64(1099511628211)


def _string_column(table: pa.Table, path: str, column_name: str) -> list[str]:
    column = table.column(column_name)
    if column.null_count > 0:
        raise ValueError(f"{path} {column_name} column cannot contain null values.")
    return [str(value) for value in column.to_pylist()]


@numba.njit
def _fnv1a_hash(data: NDArray[np.uint8], start: int, length: int) -> np.uint64:
    """FNV-1a over ``data[start : start + length]``."""
    hash_val = _FNV_OFFSET_BASIS
    for i in range(start, start + length):
        hash_val ^= np.uint64(data[i])
        hash_val *= _FNV_PRIME
    return hash_val


@numba.njit
def _utf8_width(lead: int) -> int:
    if lead < 0x80:
        return 1
    if lead < 0xE0:
        return 2
    if lead < 0xF0:
        return 3
    return 4


@numba.njit(parallel=True)
def _accumulate_char_ngram_counts(
    data: NDArray[np.uint8],
    offsets: NDArray[np.int64],
    counts: NDArray[np.int32],
    n_features: int,
    min_n: int,
    max_n: int,
) -> None:
    width = np.uint64(n_features)
    for doc_i in numba.prange(counts.shape[0]):
        start = offsets[doc_i]
        end = offsets[doc_i + 1]
        # N-grams are Unicode characters. Hash the UTF-8 bytes of each window.
        n_bytes = end - start
        char_starts = np.empty(n_bytes + 1, dtype=np.int32)
        n_chars = 0
        cursor = start
        while cursor < end:
            char_starts[n_chars] = cursor - start
            n_chars += 1
            cursor += _utf8_width(int(data[cursor]))
        char_starts[n_chars] = n_bytes
        row = counts[doc_i]
        for n in range(min_n, max_n + 1):
            if n_chars < n:
                continue
            for char_i in range(n_chars - n + 1):
                byte_start = start + char_starts[char_i]
                byte_len = char_starts[char_i + n] - char_starts[char_i]
                row[_fnv1a_hash(data, byte_start, byte_len) % width] += 1


def _char_ngram_tfidf_dense(texts: Sequence[str]) -> NDArray[np.float32]:
    # Character n-grams, not words: code punctuation and scripts that do not
    # split words on spaces still overlap across halves. Numba counts the
    # n-grams directly so each one is not a Python string.
    min_n, max_n = CHAR_NGRAM_RANGE
    chunks = [
        (text if len(text) <= MAX_CHARS_PER_DOC else text[:MAX_CHARS_PER_DOC])
        .lower()
        .encode("utf-8")
        for text in texts
    ]
    offsets = np.empty(len(chunks) + 1, dtype=np.int64)
    cursor = 0
    for i, raw in enumerate(chunks):
        offsets[i] = cursor
        cursor += len(raw)
    offsets[-1] = cursor
    counts = np.zeros((len(chunks), HASH_N_FEATURES), dtype=np.int32)
    _accumulate_char_ngram_counts(
        np.frombuffer(b"".join(chunks), dtype=np.uint8),
        offsets,
        counts,
        HASH_N_FEATURES,
        min_n,
        max_n,
    )

    # IDF is per hashed dimension after collisions, not per n-gram. L2 so a
    # later dot product is cosine similarity.
    n_docs = counts.shape[0]
    document_frequency = np.count_nonzero(counts, axis=0).astype(np.float64)
    document_frequency += 1.0
    idf = np.log((n_docs + 1) / document_frequency) + 1.0
    weighted = counts.astype(np.float64) * idf
    normalize_inplace(weighted)
    return weighted.astype(np.float32)


def _partner_hit_matrix(
    features: NDArray[np.float32],
    partner_indices: NDArray[np.int64],
    depths: NDArray[np.int64],
    *,
    batch_size: int = LEXICAL_MATCHING_BATCH_SIZE,
    show_progress: bool = False,
) -> NDArray[np.bool_]:
    """Whether each query's partner falls within each matching depth."""
    n_docs = int(features.shape[0])
    if partner_indices.shape != (n_docs,):
        raise ValueError(
            f"partner_indices length {partner_indices.shape[0]} != n_docs {n_docs}"
        )

    hits = np.zeros((n_docs, depths.size), dtype=bool)
    with tqdm(
        total=n_docs,
        desc="lexical matching",
        unit="doc",
        disable=not show_progress,
    ) as pbar:
        for start in range(0, n_docs, batch_size):
            end = min(start + batch_size, n_docs)
            scores = features[start:end] @ features.T
            local_rows = np.arange(end - start)
            scores[local_rows, start + local_rows] = -np.inf
            partners = partner_indices[start:end]
            partner_scores = scores[local_rows, partners]
            ranks = 1 + np.sum(scores > partner_scores[:, None], axis=1)
            hits[start:end] = ranks[:, None] <= depths[None, :]
            pbar.update(end - start)
    return hits


def evaluate_paired_document_matching_lexical(
    text_parquet: str | Path,
    matching_depths: Sequence[int] = DEFAULT_MATCHING_DEPTHS,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Score paired document matching with hashed character n-gram TF-IDF cosine.

    Text parquet must have columns ``original_document_id``, ``document_id``,
    and ``text``. Each original document must appear as exactly two rows.
    Every half is queried against all other halves, excluding itself.

    Returns a DataFrame with ``matching_depth`` (count divided by ``n - 1``),
    ``matched_doc_counts``, and ``error_rate`` (1 - recall at that depth).
    Depths outside ``1 .. n - 1`` are omitted.
    """
    path = parquet_fspath(text_parquet)
    schema = read_parquet_schema(path)
    validate_string_column_schema(schema, path, "original_document_id")
    validate_string_column_schema(schema, path, "document_id")
    validate_string_column_schema(schema, path, "text")
    table = pq.read_table(
        path,
        columns=["original_document_id", "document_id", "text"],
    )
    original_document_ids = _string_column(table, path, "original_document_id")
    document_ids = _string_column(table, path, "document_id")
    texts = _string_column(table, path, "text")
    del table

    n_docs = len(texts)
    correct_indices = np.asarray(
        get_partner_indices(original_document_ids, document_ids),
        dtype=np.int64,
    )
    max_depth = n_docs - 1
    depths_array = np.asarray(
        sorted(depth for depth in matching_depths if 1 <= depth <= max_depth),
        dtype=np.int64,
    )
    if depths_array.size == 0:
        raise ValueError(
            f"No valid matching depths for n={n_docs:,}; max_depth={max_depth}"
        )

    logger.info(
        "Fitting hashed character n-gram TF-IDF on %s documents",
        f"{n_docs:,}",
    )
    features = _char_ngram_tfidf_dense(texts)
    hits = _partner_hit_matrix(
        features,
        correct_indices,
        depths_array,
        show_progress=show_progress,
    )
    hit_rate = hits.mean(axis=0)
    matching_fractions = depths_array.astype(np.float64) / max_depth
    return pd.DataFrame(
        {
            "matching_depth": matching_fractions,
            "matched_doc_counts": depths_array,
            "error_rate": 1 - hit_rate,
        }
    )
