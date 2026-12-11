"""
Streaming n-gram frequency summaries over pre-tokenized documents.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

from luxical._native import NativeSpaceSavingSummary, merge_ngram_summaries
from luxical.misc_utils import open_binary_path

T_Token = TypeVar("T_Token", bound=np.integer[Any])

EMPTY_TOKEN_U32 = np.uint32(np.iinfo(np.uint32).max)

# Batching documents before handing them to Rust amortizes Python/PyO3 call overhead
# and gives Rayon shards plenty of work per barrier while keeping memory bounded.
SHARD_BATCH_TOKEN_BUDGET = 2**20  # 1_048_576


@dataclass(frozen=True, kw_only=True)
class NgramSummary(Generic[T_Token]):
    """Summary of approximate counts of the most frequent n-grams in a collection of
    documents.
    """

    ngrams: NDArray[T_Token]
    approximate_counts: NDArray[np.int64]
    total_ngrams_seen: int
    hash_collisions_skipped: int

    def __repr__(self) -> str:
        ng = self.ngrams
        if ng.size == 0:
            return (
                f"NgramSummary(unique_ngrams=0, total_ngrams_seen={self.total_ngrams_seen}, "
                f"hash_collisions_skipped={self.hash_collisions_skipped})"
            )
        unique = int(ng.shape[0])
        width = int(ng.shape[1]) if ng.ndim >= 2 else 1
        c_lo = int(np.min(self.approximate_counts))
        c_hi = int(np.max(self.approximate_counts))
        return (
            f"NgramSummary(unique_ngrams={unique}, max_ngram_length={width}, "
            f"approx_count_min={c_lo}, approx_count_max={c_hi}, "
            f"total_ngrams_seen={self.total_ngrams_seen}, "
            f"hash_collisions_skipped={self.hash_collisions_skipped})"
        )

    def save_npz(self, path: Path | str) -> None:
        """Serialize to a single ``.npz`` (local path or fsspec URI, e.g. ``s3://...``)."""
        with open_binary_path(path, "wb") as f:
            np.savez(f, **self.__dict__)

    @classmethod
    def load_npz(cls, path: Path | str) -> NgramSummary[T_Token]:
        """Load from a ``.npz`` produced by :meth:`save_npz` (local path or fsspec URI)."""
        with open_binary_path(path, "rb") as f, np.load(f, allow_pickle=False) as npz:
            return cls(
                ngrams=np.asarray(npz["ngrams"]).copy(),
                approximate_counts=np.asarray(npz["approximate_counts"]).copy(),
                total_ngrams_seen=int(np.asarray(npz["total_ngrams_seen"]).item()),
                hash_collisions_skipped=int(
                    np.asarray(npz["hash_collisions_skipped"]).item()
                ),
            )


def _count_ngrams_in_document(num_tokens: int, max_ngram_length: int) -> int:
    total = 0
    for ngram_length in range(1, max_ngram_length + 1):
        total += max(num_tokens - ngram_length + 1, 0)
    return total


def _sample_ngram_indices(
    rng: np.random.Generator,
    num_tokens: int,
    max_ngram_length: int,
    max_ngrams_per_document: int,
) -> NDArray[np.int64]:
    """Choose which n-gram occurrences of one document to keep, in stream order."""
    total_doc_ngrams = _count_ngrams_in_document(num_tokens, max_ngram_length)
    if total_doc_ngrams <= max_ngrams_per_document:
        return np.arange(total_doc_ngrams, dtype=np.int64)
    return np.sort(
        rng.choice(
            total_doc_ngrams,
            size=max_ngrams_per_document,
            replace=False,
        ).astype(np.int64, copy=False)
    )


def _sampled_indices_for_batch(
    batch: list[NDArray[T_Token]],
    rng: np.random.Generator,
    max_ngram_length: int,
    max_ngrams_per_document: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Sample each document once so every shard of the batch sees the same occurrences."""
    parts: list[NDArray[np.int64]] = []
    offsets = [0]
    for document in batch:
        indices = _sample_ngram_indices(
            rng, len(document), max_ngram_length, max_ngrams_per_document
        )
        parts.append(indices)
        offsets.append(offsets[-1] + int(indices.shape[0]))
    flat_indices = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
    return flat_indices, np.asarray(offsets, dtype=np.int64)


def _batch_documents_by_token_budget(
    documents: Iterable[NDArray[T_Token]], token_budget: int
) -> Iterator[list[NDArray[T_Token]]]:
    batch: list[NDArray[T_Token]] = []
    batch_tokens = 0
    for document in documents:
        batch.append(document)
        batch_tokens += len(document)
        if batch_tokens >= token_budget:
            yield batch
            batch, batch_tokens = [], 0
    if batch:
        yield batch


def _validate_u32_range(arr: NDArray[Any], *, allow_empty_sentinel: bool) -> None:
    if arr.size == 0 or arr.dtype == np.uint32:
        return
    dtype = arr.dtype
    if np.issubdtype(dtype, np.signedinteger) and int(arr.min()) < 0:
        raise ValueError("Input tokens must be non-negative.")
    empty_in = int(np.iinfo(dtype).max)
    if allow_empty_sentinel:
        if dtype.itemsize > 4:
            non_empty = arr[arr != empty_in]
            if non_empty.size > 0 and int(non_empty.max()) >= int(EMPTY_TOKEN_U32):
                raise ValueError(
                    f"Input token values must be < {int(EMPTY_TOKEN_U32)}."
                )
    else:
        if np.any(arr == empty_in):
            raise ValueError("Input tokens contain reserved empty-token sentinel.")
        if dtype.itemsize > 4 and int(arr.max()) >= int(EMPTY_TOKEN_U32):
            raise ValueError(f"Input token values must be < {int(EMPTY_TOKEN_U32)}.")


def _to_u32_ngrams(ngrams: NDArray[Any], dtype: np.dtype[Any]) -> NDArray[np.uint32]:
    if dtype == np.uint32:
        return np.ascontiguousarray(ngrams, dtype=np.uint32)
    _validate_u32_range(ngrams, allow_empty_sentinel=True)
    empty_in = np.iinfo(dtype).max
    out = np.ascontiguousarray(ngrams, dtype=np.uint32)
    out[ngrams == empty_in] = EMPTY_TOKEN_U32
    return out


def _from_u32_ngrams(
    ngrams_u32: NDArray[np.uint32], dtype: np.dtype[Any]
) -> NDArray[Any]:
    if dtype == np.uint32:
        return ngrams_u32
    empty_out = np.asarray(np.iinfo(dtype).max, dtype=dtype)
    out = ngrams_u32.astype(dtype, copy=True)
    out[ngrams_u32 == EMPTY_TOKEN_U32] = empty_out
    return out


def merge_summaries(
    summaries: list[NgramSummary[T_Token]], num_top_items: int
) -> NgramSummary[T_Token]:
    """Merge multiple summaries into a single summary."""
    total_ngrams_seen = sum(s.total_ngrams_seen for s in summaries)
    hash_collisions_skipped = sum(s.hash_collisions_skipped for s in summaries)

    max_ngram_length = summaries[0].ngrams.shape[1]
    dtype = summaries[0].ngrams.dtype
    assert all(s.ngrams.shape[1] == max_ngram_length for s in summaries)
    assert all(s.ngrams.dtype == dtype for s in summaries)

    ngrams_u32_list = [_to_u32_ngrams(s.ngrams, dtype) for s in summaries]
    counts_i64_list = [
        np.ascontiguousarray(s.approximate_counts, dtype=np.int64) for s in summaries
    ]
    merged_u32, merged_counts, extra_collisions = merge_ngram_summaries(
        ngrams_u32_list, counts_i64_list, num_top_items
    )

    return NgramSummary(
        ngrams=_from_u32_ngrams(merged_u32, dtype),
        approximate_counts=merged_counts,
        total_ngrams_seen=total_ngrams_seen,
        hash_collisions_skipped=hash_collisions_skipped + int(extra_collisions),
    )


def space_saving_ngram_summary(
    tokenized_texts: Iterable[NDArray[T_Token]],
    max_ngram_length: int = 5,
    num_top_items: int = 10_000_000,
    num_shards: int = 1,
    max_ngrams_per_document: int | None = None,
    random_seed: int | None = None,
) -> NgramSummary[T_Token]:
    """Apply the space-saving summary algorithm [1] to all n-grams up to a certain length to
    derive approximate counts for the top items.

    If `num_shards` is greater than one, the n-gram keyspace is split by hash into that
    many independent summaries, each with `num_top_items // num_shards` slots, which are
    updated in parallel by Rust Rayon threads and then concatenated. Each shard sees about
    1 / `num_shards` of the n-gram occurrences with 1 / `num_shards` of the slots, so the
    error bound on an n-gram's count is about the same as without sharding. The retained
    n-grams will differ from the unsharded summary, however, in the lowest-count tail.

    When `max_ngrams_per_document` is set, each document contributes at most that many
    randomly sampled n-gram occurrences across all lengths from 1 to `max_ngram_length`.
    Shards share that one sample, so the cap applies to the document rather than to each
    shard. `random_seed` fixes the sample.

    [1] https://www.cs.ucsb.edu/sites/default/files/documents/2005-23.pdf
    """
    if max_ngram_length < 1:
        raise ValueError("`max_ngram_length` must be at least 1.")
    if num_shards < 1:
        raise ValueError("`num_shards` must be at least 1.")
    if num_top_items < num_shards:
        raise ValueError("`num_top_items` must be at least `num_shards`.")
    if max_ngrams_per_document is not None and max_ngrams_per_document < 0:
        raise ValueError("`max_ngrams_per_document` must be non-negative.")

    tokenized_texts_iter = iter(tokenized_texts)
    try:
        first_doc = next(tokenized_texts_iter)
    except StopIteration:
        return NgramSummary(
            ngrams=np.empty((0, max_ngram_length), dtype=np.uint32),  # type: ignore[arg-type]
            approximate_counts=np.empty(0, dtype=np.int64),
            total_ngrams_seen=0,
            hash_collisions_skipped=0,
        )

    docs_for_processing: Iterable[NDArray[T_Token]] = chain(
        [first_doc], tokenized_texts_iter
    )
    dtype = first_doc.dtype
    rng = (
        np.random.default_rng(random_seed)
        if max_ngrams_per_document is not None
        else None
    )

    native = NativeSpaceSavingSummary(max_ngram_length, num_top_items, num_shards)
    for batch in _batch_documents_by_token_budget(
        docs_for_processing, SHARD_BATCH_TOKEN_BUDGET
    ):
        lengths = [len(doc) for doc in batch]
        document_offsets = np.empty(len(batch) + 1, dtype=np.int64)
        document_offsets[0] = 0
        np.cumsum(lengths, out=document_offsets[1:])

        flat_raw = (
            np.concatenate(batch)
            if document_offsets[-1] > 0
            else np.empty(0, dtype=dtype)
        )
        _validate_u32_range(flat_raw, allow_empty_sentinel=False)
        flat_tokens = np.ascontiguousarray(flat_raw, dtype=np.uint32)

        if max_ngrams_per_document is None:
            native.update_batch(flat_tokens, document_offsets)
        else:
            assert rng is not None
            sampled_flat_indices, sampled_offsets = _sampled_indices_for_batch(
                batch, rng, max_ngram_length, max_ngrams_per_document
            )
            native.update_batch(
                flat_tokens, document_offsets, sampled_flat_indices, sampled_offsets
            )

    ngrams_u32, counts, total_seen, collisions = native.finish()
    return NgramSummary(
        ngrams=_from_u32_ngrams(ngrams_u32, dtype),
        approximate_counts=counts,
        total_ngrams_seen=int(total_seen),
        hash_collisions_skipped=int(collisions),
    )
