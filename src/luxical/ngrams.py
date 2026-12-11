"""
This module contains tools for identifying and Bag-of-Words representing ngrams
in pre-tokenized documents.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from typing import Any, Generic, Iterable, Iterator, TypeAlias, TypeVar

import numba
import numpy as np
import scipy.sparse as sp
from numba.typed import Dict as NumbaTypedDict
from numpy.typing import NDArray
from tqdm.auto import tqdm

from luxical.misc_utils import open_binary_path

T_Token = TypeVar("T_Token", bound=np.integer[Any])

# Sharded summaries assign each ngram to a shard using hash bits that the hash table
# does not index by, so shard membership is independent of table placement.
_SHARD_HASH_SHIFT = np.uint64(40)

# Sharded updates hand each thread a batch of documents at a time. Larger batches amortize
# synchronization between shards while smaller ones keep the shards' progress in step.
SHARD_BATCH_TOKEN_BUDGET = 2**20  # 1_048_576
BOW_PREFETCH_CHUNKS_PER_WORKER = 4

_BOW_EXECUTOR_LOCK = threading.Lock()
_BOW_EXECUTORS: dict[int, ThreadPoolExecutor] = {}


@dataclass(frozen=True, kw_only=True)
class NgramSummary(Generic[T_Token]):
    """Summary of approximate counts of the most frequent ngrams in a collection of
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


@dataclass
class _SpaceSavingState(Generic[T_Token]):
    """Internal state for the space-saving summary algorithm."""

    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32]
    ngs: NDArray[T_Token]
    nghs: NDArray[np.int64]
    sorted_counts: NDArray[np.int64]
    collisions: int = 0
    total_seen: int = 0

    def to_summary(self) -> NgramSummary[T_Token]:
        # If we got fewer than `num_top_items` ngrams, we need to resize the arrays.
        # Occupied slots are at the back, since slots are filled from the highest index.
        first_kept_slot = self.ngs.shape[0] - len(self.ngram_hash_to_idx)
        return NgramSummary(
            ngrams=self.ngs[first_kept_slot:],
            approximate_counts=self.sorted_counts[first_kept_slot:],
            total_ngrams_seen=self.total_seen,
            hash_collisions_skipped=self.collisions,
        )


@dataclass
class _CapacityLimitedState(Generic[T_Token]):
    """Internal state for the exact capacity-limited summary algorithm."""

    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32]
    ngs: NDArray[T_Token]
    counts: NDArray[np.int64]
    current_size: int = 0
    collisions: int = 0
    total_seen: int = 0

    def to_summary(self) -> NgramSummary[T_Token]:
        sort_indices = np.argsort(self.counts[: self.current_size])
        return NgramSummary(
            ngrams=self.ngs[: self.current_size][sort_indices],
            approximate_counts=self.counts[: self.current_size][sort_indices],
            total_ngrams_seen=self.total_seen,
            hash_collisions_skipped=self.collisions,
        )


@numba.njit(inline="always")
def _shard_of_hash(ngram_hash: np.int64, num_shards: int) -> np.uint64:
    return (np.uint64(ngram_hash) >> _SHARD_HASH_SHIFT) % np.uint64(num_shards)


@numba.njit(error_model="numpy", inline="always")
def _space_saving_apply_ngram_jit(
    ng: NDArray[T_Token],
    ngh: np.int64,
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    nghs: NDArray[np.int64],
    sorted_counts: NDArray[np.int64],
    empty_token_val: int,
) -> int:
    """Count one ngram, evicting the current minimum when the summary is full."""
    if ngh in ngram_hash_to_idx:
        current_idx = ngram_hash_to_idx[ngh]
        # In the unlikely event of a hash-collision, track it and skip this item.
        if not np.array_equal(ngs[current_idx], ng):
            return 1

        # Determine the new count and index.
        current_count = sorted_counts[current_idx]
        new_count = current_count + 1
        new_idx = np.searchsorted(sorted_counts, new_count, side="left") - 1
        new_idx = np.uint32(new_idx)

        # Swap the current and new indices.
        # The target ngram moves to the current idx and easily for us the
        # current count is already correct.
        target_ng = ngs[new_idx]
        target_ngh = nghs[new_idx]
        assert sorted_counts[new_idx] == current_count
        ngs[current_idx] = target_ng
        nghs[current_idx] = target_ngh
        ngram_hash_to_idx[target_ngh] = current_idx

        # The currently updated ngram moves to the new idx and gets a new count.
        ngs[new_idx] = ng
        nghs[new_idx] = ngh
        ngram_hash_to_idx[ngh] = new_idx
        sorted_counts[new_idx] = new_count
        return 0

    # Evict the lowest-count ngram, which is at the front of the array
    # since the array is sorted by count.
    evict_idx = np.uint32(0)
    evict_ngh = nghs[evict_idx]
    evict_count = sorted_counts[evict_idx]
    if evict_count > 0:
        del ngram_hash_to_idx[evict_ngh]

    # Replace the evicted ngram with the new one, performing a swap
    # to keep the count array sorted.
    new_count = evict_count + 1
    new_idx = np.searchsorted(sorted_counts, new_count, side="left") - 1
    new_idx = np.uint32(new_idx)
    assert sorted_counts[new_idx] == evict_count

    # Moving an evicted ngram back to its own slot would re-register its hash.
    target_ng = ngs[new_idx]
    if new_idx != evict_idx and not np.all(target_ng == empty_token_val):
        target_ngh = nghs[new_idx]
        ngs[evict_idx] = target_ng
        nghs[evict_idx] = target_ngh
        ngram_hash_to_idx[target_ngh] = evict_idx
        sorted_counts[evict_idx] = evict_count

    # Place the new ngram into the new idx slot.
    ngs[new_idx] = ng
    nghs[new_idx] = ngh
    ngram_hash_to_idx[ngh] = new_idx
    sorted_counts[new_idx] = new_count
    return 0


@numba.njit(error_model="numpy")
def _space_saving_summary_single_document_update_jit(
    tokens: NDArray[T_Token],
    ng: NDArray[T_Token],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    nghs: NDArray[np.int64],
    sorted_counts: NDArray[np.int64],
    shard_index: int,
    num_shards: int,
    empty_token_val: int,
) -> tuple[int, int]:
    """The update step for a single document.

    This is the "hot path" of the algorithm, so we compile it with numba.

    Instead of using linked-list-like data structures to enable fast updates to the
    lowest-count item in the summary (as in the paper), we instead split our
    ngram-to-count mapping into an ngram-to-index mapping and an always-sorted counts
    array which allows for constant-time identification of the lowest-count item in
    exchange for requiring a binary search at every update. This is theoretically
    slower but easier to implement in the array-centric numba paradigm.

    When `num_shards` is greater than one, only the ngrams belonging to `shard_index` are
    counted, but the returned total still covers every ngram in the document.
    """
    hash_collisions = 0
    assert not np.any(tokens == empty_token_val), "reserved value"
    max_ngram_length = ngs.shape[1]
    total_ngrams_seen = 0
    for ngram_length in range(1, max_ngram_length + 1):
        num_ngrams_of_this_len = len(tokens) - ngram_length + 1
        for i in range(num_ngrams_of_this_len):
            ng[:] = empty_token_val
            ng[:ngram_length] = tokens[i : i + ngram_length]
            # We work with a hash of the ngram array because dictionaries don't
            # allow arrays as keys.
            ngh = fnv1a_hash_array_to_int64(ng)
            if num_shards > 1 and _shard_of_hash(ngh, num_shards) != np.uint64(
                shard_index
            ):
                continue
            hash_collisions += _space_saving_apply_ngram_jit(
                ng,
                ngh,
                ngram_hash_to_idx,
                ngs,
                nghs,
                sorted_counts,
                empty_token_val,
            )
        # Documents shorter than the ngram length contribute no ngrams of that length.
        total_ngrams_seen += max(num_ngrams_of_this_len, 0)
    return hash_collisions, total_ngrams_seen


@numba.njit(error_model="numpy", nogil=True)
def _space_saving_summary_batch_update_jit(
    flat_tokens: NDArray[T_Token],
    document_offsets: NDArray[np.int64],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    nghs: NDArray[np.int64],
    sorted_counts: NDArray[np.int64],
    shard_index: int,
    num_shards: int,
    empty_token_val: int,
) -> tuple[int, int]:
    """Update one shard with every document of a batch.

    Releasing the GIL lets the shards of a batch run concurrently in plain Python threads.
    """
    hash_collisions = 0
    total_ngrams_seen = 0
    ng = np.full(ngs.shape[1], empty_token_val, dtype=flat_tokens.dtype)
    for document in range(document_offsets.shape[0] - 1):
        document_collisions, document_ngrams_seen = (
            _space_saving_summary_single_document_update_jit(
                flat_tokens[
                    document_offsets[document] : document_offsets[document + 1]
                ],
                ng,
                ngram_hash_to_idx,
                ngs,
                nghs,
                sorted_counts,
                shard_index,
                num_shards,
                empty_token_val,
            )
        )
        hash_collisions += document_collisions
        total_ngrams_seen += document_ngrams_seen
    return hash_collisions, total_ngrams_seen


@numba.njit(error_model="numpy")
def _space_saving_summary_sampled_document_update_jit(
    tokens: NDArray[T_Token],
    sampled_flat_indices: NDArray[np.int64],
    ng: NDArray[T_Token],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    nghs: NDArray[np.int64],
    sorted_counts: NDArray[np.int64],
    shard_index: int,
    num_shards: int,
    empty_token_val: int,
) -> tuple[int, int]:
    """Update space-saving counts from one document's sampled ngram occurrences.

    The returned total counts every sampled occurrence, including ones that belong to
    other shards.
    """
    hash_collisions = 0
    total_ngrams_seen = 0
    assert not np.any(tokens == empty_token_val), "reserved value"
    max_ngram_length = ngs.shape[1]
    sampled_idx_position = 0
    running_offset = 0
    for ngram_length in range(1, max_ngram_length + 1):
        num_ngrams_of_this_len = len(tokens) - ngram_length + 1
        if num_ngrams_of_this_len <= 0:
            continue
        next_offset = running_offset + num_ngrams_of_this_len
        while (
            sampled_idx_position < sampled_flat_indices.shape[0]
            and sampled_flat_indices[sampled_idx_position] < next_offset
        ):
            document_ngram_offset = (
                sampled_flat_indices[sampled_idx_position] - running_offset
            )
            ng[:] = empty_token_val
            ng[:ngram_length] = tokens[
                document_ngram_offset : document_ngram_offset + ngram_length
            ]
            ngh = fnv1a_hash_array_to_int64(ng)
            total_ngrams_seen += 1
            sampled_idx_position += 1
            if num_shards > 1 and _shard_of_hash(ngh, num_shards) != np.uint64(
                shard_index
            ):
                continue
            hash_collisions += _space_saving_apply_ngram_jit(
                ng,
                ngh,
                ngram_hash_to_idx,
                ngs,
                nghs,
                sorted_counts,
                empty_token_val,
            )
        running_offset = next_offset
    return hash_collisions, total_ngrams_seen


@numba.njit(error_model="numpy", nogil=True)
def _space_saving_summary_sampled_batch_update_jit(
    flat_tokens: NDArray[T_Token],
    document_offsets: NDArray[np.int64],
    sampled_flat_indices: NDArray[np.int64],
    sampled_offsets: NDArray[np.int64],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    nghs: NDArray[np.int64],
    sorted_counts: NDArray[np.int64],
    shard_index: int,
    num_shards: int,
    empty_token_val: int,
) -> tuple[int, int]:
    """Update one shard from the sampled occurrences of every document in a batch."""
    hash_collisions = 0
    total_ngrams_seen = 0
    ng = np.full(ngs.shape[1], empty_token_val, dtype=flat_tokens.dtype)
    for document in range(document_offsets.shape[0] - 1):
        document_collisions, document_ngrams_seen = (
            _space_saving_summary_sampled_document_update_jit(
                flat_tokens[
                    document_offsets[document] : document_offsets[document + 1]
                ],
                sampled_flat_indices[
                    sampled_offsets[document] : sampled_offsets[document + 1]
                ],
                ng,
                ngram_hash_to_idx,
                ngs,
                nghs,
                sorted_counts,
                shard_index,
                num_shards,
                empty_token_val,
            )
        )
        hash_collisions += document_collisions
        total_ngrams_seen += document_ngrams_seen
    return hash_collisions, total_ngrams_seen


@numba.njit(error_model="numpy", inline="always")
def _update_capacity_limited_summary_occurrence_jit(
    ng: NDArray[T_Token],
    ngh: np.int64,
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    counts: NDArray[np.int64],
    current_size: int,
    continue_after_capacity: bool,
) -> tuple[int, int, bool]:
    if ngh in ngram_hash_to_idx:
        idx = ngram_hash_to_idx[ngh]
        if not np.array_equal(ngs[idx], ng):
            return 1, current_size, False
        counts[idx] += 1
        return 0, current_size, False

    capacity = counts.shape[0]
    if current_size < capacity:
        insert_idx = np.uint32(current_size)
        ngs[insert_idx] = ng
        counts[insert_idx] = 1
        ngram_hash_to_idx[ngh] = insert_idx
        new_size = current_size + 1
        should_stop = (not continue_after_capacity) and new_size == capacity
        return 0, new_size, should_stop

    if continue_after_capacity:
        return 0, current_size, False
    return 0, current_size, True


@numba.njit(error_model="numpy")
def _capacity_limited_summary_single_document_update_jit(
    tokens: NDArray[T_Token],
    ng: NDArray[T_Token],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    counts: NDArray[np.int64],
    empty_token_val: int,
    current_size: int,
    continue_after_capacity: bool,
    shard_index: int,
    num_shards: int,
) -> tuple[int, int, int, bool]:
    """Update exact counts for one document.

    When `num_shards` is greater than one, only the ngrams belonging to `shard_index`
    are tracked. The returned total still covers every ngram walked, including ones
    that belong to other shards, so callers can tell how far into the stream this
    shard got before it stopped.
    """
    hash_collisions = 0
    total_ngrams_seen = 0
    should_stop = False
    assert not np.any(tokens == empty_token_val), "reserved value"
    max_ngram_length = ngs.shape[1]
    for ngram_length in range(1, max_ngram_length + 1):
        num_ngrams_of_this_len = len(tokens) - ngram_length + 1
        for i in range(num_ngrams_of_this_len):
            ng[:] = empty_token_val
            ng[:ngram_length] = tokens[i : i + ngram_length]
            ngh = fnv1a_hash_array_to_int64(ng)
            total_ngrams_seen += 1
            if num_shards > 1 and _shard_of_hash(ngh, num_shards) != np.uint64(
                shard_index
            ):
                continue
            collision_count, current_size, should_stop = (
                _update_capacity_limited_summary_occurrence_jit(
                    ng=ng,
                    ngh=ngh,
                    ngram_hash_to_idx=ngram_hash_to_idx,
                    ngs=ngs,
                    counts=counts,
                    current_size=current_size,
                    continue_after_capacity=continue_after_capacity,
                )
            )
            hash_collisions += collision_count
            if should_stop:
                return hash_collisions, total_ngrams_seen, current_size, True
    return hash_collisions, total_ngrams_seen, current_size, False


@numba.njit(error_model="numpy", nogil=True)
def _capacity_limited_summary_batch_update_jit(
    flat_tokens: NDArray[T_Token],
    document_offsets: NDArray[np.int64],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    counts: NDArray[np.int64],
    shard_index: int,
    num_shards: int,
    empty_token_val: int,
    current_size: int,
    continue_after_capacity: bool,
) -> tuple[int, int, int, bool]:
    """Update one shard with every document of a batch.

    Releasing the GIL lets the shards of a batch run concurrently in plain Python threads.
    A shard that has already stopped stays stopped, so later batches do not wake it.
    """
    if (not continue_after_capacity) and current_size >= counts.shape[0]:
        return 0, 0, current_size, True

    hash_collisions = 0
    total_ngrams_seen = 0
    should_stop = False
    ng = np.full(ngs.shape[1], empty_token_val, dtype=flat_tokens.dtype)
    for document in range(document_offsets.shape[0] - 1):
        (
            document_collisions,
            document_ngrams_seen,
            current_size,
            should_stop,
        ) = _capacity_limited_summary_single_document_update_jit(
            flat_tokens[document_offsets[document] : document_offsets[document + 1]],
            ng,
            ngram_hash_to_idx,
            ngs,
            counts,
            empty_token_val,
            current_size,
            continue_after_capacity,
            shard_index,
            num_shards,
        )
        hash_collisions += document_collisions
        total_ngrams_seen += document_ngrams_seen
        if should_stop:
            break
    return hash_collisions, total_ngrams_seen, current_size, should_stop


@numba.njit(error_model="numpy")
def _capacity_limited_summary_sampled_document_update_jit(
    tokens: NDArray[T_Token],
    sampled_flat_indices: NDArray[np.int64],
    ng: NDArray[T_Token],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    counts: NDArray[np.int64],
    empty_token_val: int,
    current_size: int,
    continue_after_capacity: bool,
    shard_index: int,
    num_shards: int,
) -> tuple[int, int, int, bool]:
    """Update exact counts from one document's sampled ngram occurrences.

    The returned total counts every sampled occurrence walked, including ones that
    belong to other shards.
    """
    hash_collisions = 0
    total_ngrams_seen = 0
    should_stop = False
    assert not np.any(tokens == empty_token_val), "reserved value"
    max_ngram_length = ngs.shape[1]
    sampled_idx_position = 0
    running_offset = 0
    for ngram_length in range(1, max_ngram_length + 1):
        num_ngrams_of_this_len = len(tokens) - ngram_length + 1
        if num_ngrams_of_this_len <= 0:
            continue
        next_offset = running_offset + num_ngrams_of_this_len
        while (
            sampled_idx_position < sampled_flat_indices.shape[0]
            and sampled_flat_indices[sampled_idx_position] < next_offset
        ):
            document_ngram_offset = (
                sampled_flat_indices[sampled_idx_position] - running_offset
            )
            ng[:] = empty_token_val
            ng[:ngram_length] = tokens[
                document_ngram_offset : document_ngram_offset + ngram_length
            ]
            ngh = fnv1a_hash_array_to_int64(ng)
            total_ngrams_seen += 1
            sampled_idx_position += 1
            if num_shards > 1 and _shard_of_hash(ngh, num_shards) != np.uint64(
                shard_index
            ):
                continue
            collision_count, current_size, should_stop = (
                _update_capacity_limited_summary_occurrence_jit(
                    ng=ng,
                    ngh=ngh,
                    ngram_hash_to_idx=ngram_hash_to_idx,
                    ngs=ngs,
                    counts=counts,
                    current_size=current_size,
                    continue_after_capacity=continue_after_capacity,
                )
            )
            hash_collisions += collision_count
            if should_stop:
                return hash_collisions, total_ngrams_seen, current_size, True
        running_offset = next_offset
    return hash_collisions, total_ngrams_seen, current_size, False


@numba.njit(error_model="numpy", nogil=True)
def _capacity_limited_summary_sampled_batch_update_jit(
    flat_tokens: NDArray[T_Token],
    document_offsets: NDArray[np.int64],
    sampled_flat_indices: NDArray[np.int64],
    sampled_offsets: NDArray[np.int64],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    ngs: NDArray[T_Token],
    counts: NDArray[np.int64],
    shard_index: int,
    num_shards: int,
    empty_token_val: int,
    current_size: int,
    continue_after_capacity: bool,
) -> tuple[int, int, int, bool]:
    """Update one shard from the sampled occurrences of every document in a batch."""
    if (not continue_after_capacity) and current_size >= counts.shape[0]:
        return 0, 0, current_size, True

    hash_collisions = 0
    total_ngrams_seen = 0
    should_stop = False
    ng = np.full(ngs.shape[1], empty_token_val, dtype=flat_tokens.dtype)
    for document in range(document_offsets.shape[0] - 1):
        (
            document_collisions,
            document_ngrams_seen,
            current_size,
            should_stop,
        ) = _capacity_limited_summary_sampled_document_update_jit(
            flat_tokens[document_offsets[document] : document_offsets[document + 1]],
            sampled_flat_indices[
                sampled_offsets[document] : sampled_offsets[document + 1]
            ],
            ng,
            ngram_hash_to_idx,
            ngs,
            counts,
            empty_token_val,
            current_size,
            continue_after_capacity,
            shard_index,
            num_shards,
        )
        hash_collisions += document_collisions
        total_ngrams_seen += document_ngrams_seen
        if should_stop:
            break
    return hash_collisions, total_ngrams_seen, current_size, should_stop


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
    """Choose which ngram occurrences of one document to keep, in stream order."""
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


def merge_summaries(
    summaries: list[NgramSummary[T_Token]], num_top_items: int
) -> NgramSummary[T_Token]:
    """Merge multiple summaries into a single summary."""
    # Use a dictionary to map ngram hashes to indices in the arrays.
    ngh_to_idx: dict[int, int] = {}

    # Calculate total stats
    total_ngrams_seen = sum(s.total_ngrams_seen for s in summaries)
    hash_collisions_skipped = sum(s.hash_collisions_skipped for s in summaries)

    max_ngram_length = summaries[0].ngrams.shape[1]
    dtype = summaries[0].ngrams.dtype
    assert all(s.ngrams.shape[1] == max_ngram_length for s in summaries)
    assert all(s.ngrams.dtype == dtype for s in summaries)

    # Pre-allocate arrays and resize as needed.
    initial_capacity = 4096
    merged_ngrams = np.empty((initial_capacity, max_ngram_length), dtype=dtype)
    merged_counts = np.empty(initial_capacity, dtype=np.int64)
    current_size = 0

    for summary in summaries:
        for i, ngram in enumerate(summary.ngrams):
            count = summary.approximate_counts[i]
            ngh = int(fnv1a_hash_array_to_int64(ngram))
            if ngh in ngh_to_idx:
                idx = ngh_to_idx[ngh]
                if not np.array_equal(merged_ngrams[idx], ngram):
                    hash_collisions_skipped += 1
                    continue
                merged_counts[idx] += int(count)
            else:
                if current_size == len(merged_counts):
                    new_capacity = len(merged_counts) * 2
                    merged_ngrams = np.resize(
                        merged_ngrams, (new_capacity, max_ngram_length)
                    )
                    merged_counts = np.resize(merged_counts, new_capacity)

                idx = current_size
                ngh_to_idx[ngh] = idx
                merged_ngrams[idx] = ngram
                merged_counts[idx] = int(count)
                current_size += 1

    # Trim arrays to actual size
    merged_ngrams = merged_ngrams[:current_size]
    merged_counts = merged_counts[:current_size]

    # Get top ngrams
    num_to_keep = min(num_top_items, current_size)
    top_indices = np.argpartition(merged_counts, -num_to_keep)[-num_to_keep:]
    final_ngrams = merged_ngrams[top_indices]
    final_counts = merged_counts[top_indices]
    sort_indices = np.argsort(final_counts)
    final_ngrams = final_ngrams[sort_indices]
    final_counts = final_counts[sort_indices]

    return NgramSummary(
        ngrams=final_ngrams,
        approximate_counts=final_counts,
        total_ngrams_seen=total_ngrams_seen,
        hash_collisions_skipped=hash_collisions_skipped,
    )


def _new_space_saving_state(
    num_slots: int, max_ngram_length: int, dtype: np.dtype[Any]
) -> _SpaceSavingState[Any]:
    # We use a special token value to signify empty slots in the ngram arrays.
    empty_token_val = np.iinfo(dtype).max

    return _SpaceSavingState(
        ngram_hash_to_idx=NumbaTypedDict.empty(
            key_type=numba.int64, value_type=numba.uint32, n_keys=num_slots
        ),
        ngs=np.full((num_slots, max_ngram_length), empty_token_val, dtype=dtype),
        nghs=np.zeros(num_slots, dtype=np.int64),
        sorted_counts=np.zeros(num_slots, dtype=np.int64),
    )


def _new_capacity_limited_state(
    num_slots: int, max_ngram_length: int, dtype: np.dtype[Any]
) -> _CapacityLimitedState[Any]:
    empty_token_val = np.iinfo(dtype).max
    return _CapacityLimitedState(
        ngram_hash_to_idx=NumbaTypedDict.empty(
            key_type=numba.int64, value_type=numba.uint32, n_keys=num_slots
        ),
        ngs=np.full((num_slots, max_ngram_length), empty_token_val, dtype=dtype),
        counts=np.zeros(num_slots, dtype=np.int64),
    )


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


def _space_saving_summary_sharded(
    documents: Iterable[NDArray[T_Token]],
    *,
    max_ngram_length: int,
    num_top_items: int,
    num_shards: int,
    dtype: np.dtype[Any],
    max_ngrams_per_document: int | None = None,
    rng: np.random.Generator | None = None,
) -> NgramSummary[T_Token]:
    empty_token_val = np.iinfo(dtype).max
    base_slots, extra_slots = divmod(num_top_items, num_shards)
    states = [
        _new_space_saving_state(
            base_slots + (shard_index < extra_slots), max_ngram_length, dtype
        )
        for shard_index in range(num_shards)
    ]

    total_ngrams_seen = 0
    with ThreadPoolExecutor(max_workers=num_shards) as pool:
        for batch in _batch_documents_by_token_budget(
            documents, SHARD_BATCH_TOKEN_BUDGET
        ):
            document_offsets = np.concatenate(
                [[0], np.cumsum([len(document) for document in batch])]
            )
            flat_tokens = np.concatenate(batch)
            if max_ngrams_per_document is None:
                futures = [
                    pool.submit(
                        _space_saving_summary_batch_update_jit,
                        flat_tokens,
                        document_offsets,
                        state.ngram_hash_to_idx,
                        state.ngs,
                        state.nghs,
                        state.sorted_counts,
                        shard_index,
                        num_shards,
                        empty_token_val,
                    )
                    for shard_index, state in enumerate(states)
                ]
            else:
                assert rng is not None
                sampled_flat_indices, sampled_offsets = _sampled_indices_for_batch(
                    batch, rng, max_ngram_length, max_ngrams_per_document
                )
                futures = [
                    pool.submit(
                        _space_saving_summary_sampled_batch_update_jit,
                        flat_tokens,
                        document_offsets,
                        sampled_flat_indices,
                        sampled_offsets,
                        state.ngram_hash_to_idx,
                        state.ngs,
                        state.nghs,
                        state.sorted_counts,
                        shard_index,
                        num_shards,
                        empty_token_val,
                    )
                    for shard_index, state in enumerate(states)
                ]
            shard_results = [future.result() for future in futures]
            for state, (hash_collisions, _) in zip(states, shard_results):
                state.collisions += hash_collisions
            # Every shard reports the ngram total of the whole batch, so count it once.
            total_ngrams_seen += shard_results[0][1]

    # Shards hold disjoint ngrams, so merging them is a concatenation.
    shard_summaries = [state.to_summary() for state in states]
    approximate_counts = np.concatenate(
        [summary.approximate_counts for summary in shard_summaries]
    )
    ngrams = np.concatenate([summary.ngrams for summary in shard_summaries])
    ascending_count_order = np.argsort(approximate_counts, kind="stable")
    return NgramSummary(
        ngrams=ngrams[ascending_count_order],
        approximate_counts=approximate_counts[ascending_count_order],
        total_ngrams_seen=total_ngrams_seen,
        hash_collisions_skipped=sum(state.collisions for state in states),
    )


def space_saving_ngram_summary(
    tokenized_texts: Iterable[NDArray[T_Token]],
    max_ngram_length: int = 5,
    num_top_items: int = 10_000_000,
    num_shards: int = 1,
    max_ngrams_per_document: int | None = None,
    random_seed: int | None = None,
) -> NgramSummary[T_Token]:
    """Apply the space-saving summary algorithm [1] to all ngrams up to a certain length to
    derive approximate counts for the top items.

    If `num_shards` is greater than one, the ngram keyspace is split by hash into that
    many independent summaries, each with `num_top_items // num_shards` slots, which are
    updated by parallel threads and then concatenated. Each shard sees about
    1 / `num_shards` of the ngram occurrences with 1 / `num_shards` of the slots, so the
    error bound on an ngram's count is about the same as without sharding. The retained
    ngrams will differ from the unsharded summary, however, in the lowest-count tail.

    When `max_ngrams_per_document` is set, each document contributes at most that many
    randomly sampled ngram occurrences across all lengths from 1 to `max_ngram_length`.
    Shards share that one sample, so the cap applies to the document rather than to each
    shard. `random_seed` fixes the sample.

    [1] https://www.cs.ucsb.edu/sites/default/files/documents/2005-23.pdf
    """
    if num_shards < 1:
        raise ValueError("`num_shards` must be at least 1.")
    if num_top_items < num_shards:
        raise ValueError("`num_top_items` must be at least `num_shards`.")
    if max_ngrams_per_document is not None and max_ngrams_per_document < 0:
        raise ValueError("`max_ngrams_per_document` must be non-negative.")

    # Peek at tokens to get dtype.
    tokenized_texts_iter = iter(tokenized_texts)
    try:
        first_doc = next(tokenized_texts_iter)
    except StopIteration:
        # Handle empty input.
        return NgramSummary(
            ngrams=np.empty((0, max_ngram_length), dtype=np.uint32),  # type: ignore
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

    if num_shards > 1:
        return _space_saving_summary_sharded(
            docs_for_processing,
            max_ngram_length=max_ngram_length,
            num_top_items=num_top_items,
            num_shards=num_shards,
            dtype=dtype,
            max_ngrams_per_document=max_ngrams_per_document,
            rng=rng,
        )

    empty_token_val = np.iinfo(dtype).max
    # We work with a temporary buffer for the current ngram to avoid re-allocating it.
    ng = np.full(max_ngram_length, empty_token_val, dtype=dtype)

    state = _new_space_saving_state(num_top_items, max_ngram_length, dtype)
    for tokens in docs_for_processing:
        if max_ngrams_per_document is None:
            hash_collisions, total_ngrams_seen = (
                _space_saving_summary_single_document_update_jit(
                    tokens=tokens,
                    ng=ng,
                    ngram_hash_to_idx=state.ngram_hash_to_idx,
                    ngs=state.ngs,
                    nghs=state.nghs,
                    sorted_counts=state.sorted_counts,
                    shard_index=0,
                    num_shards=1,
                    empty_token_val=empty_token_val,
                )
            )
        else:
            assert rng is not None
            sampled_flat_indices = _sample_ngram_indices(
                rng, len(tokens), max_ngram_length, max_ngrams_per_document
            )
            hash_collisions, total_ngrams_seen = (
                _space_saving_summary_sampled_document_update_jit(
                    tokens,
                    sampled_flat_indices,
                    ng,
                    state.ngram_hash_to_idx,
                    state.ngs,
                    state.nghs,
                    state.sorted_counts,
                    0,
                    1,
                    empty_token_val,
                )
            )
        state.collisions += hash_collisions
        state.total_seen += total_ngrams_seen

    return state.to_summary()


def _capacity_limited_summary_sharded(
    documents: Iterable[NDArray[T_Token]],
    *,
    max_ngram_length: int,
    max_unique_ngrams: int,
    num_shards: int,
    dtype: np.dtype[Any],
    continue_after_capacity: bool,
    max_ngrams_per_document: int | None = None,
    rng: np.random.Generator | None = None,
) -> NgramSummary[T_Token]:
    empty_token_val = np.iinfo(dtype).max
    base_slots, extra_slots = divmod(max_unique_ngrams, num_shards)
    states = [
        _new_capacity_limited_state(
            base_slots + (shard_index < extra_slots), max_ngram_length, dtype
        )
        for shard_index in range(num_shards)
    ]

    total_ngrams_seen = 0
    with ThreadPoolExecutor(max_workers=num_shards) as pool:
        for batch in _batch_documents_by_token_budget(
            documents, SHARD_BATCH_TOKEN_BUDGET
        ):
            document_offsets = np.concatenate(
                [[0], np.cumsum([len(document) for document in batch])]
            )
            flat_tokens = np.concatenate(batch)
            if max_ngrams_per_document is None:
                futures = [
                    pool.submit(
                        _capacity_limited_summary_batch_update_jit,
                        flat_tokens,
                        document_offsets,
                        state.ngram_hash_to_idx,
                        state.ngs,
                        state.counts,
                        shard_index,
                        num_shards,
                        empty_token_val,
                        state.current_size,
                        continue_after_capacity,
                    )
                    for shard_index, state in enumerate(states)
                ]
            else:
                assert rng is not None
                sampled_flat_indices, sampled_offsets = _sampled_indices_for_batch(
                    batch, rng, max_ngram_length, max_ngrams_per_document
                )
                futures = [
                    pool.submit(
                        _capacity_limited_summary_sampled_batch_update_jit,
                        flat_tokens,
                        document_offsets,
                        sampled_flat_indices,
                        sampled_offsets,
                        state.ngram_hash_to_idx,
                        state.ngs,
                        state.counts,
                        shard_index,
                        num_shards,
                        empty_token_val,
                        state.current_size,
                        continue_after_capacity,
                    )
                    for shard_index, state in enumerate(states)
                ]
            shard_results = [future.result() for future in futures]
            batch_ngrams_seen = 0
            for state, (hash_collisions, ngrams_seen, current_size, _) in zip(
                states, shard_results
            ):
                state.collisions += hash_collisions
                state.current_size = int(current_size)
                if ngrams_seen > batch_ngrams_seen:
                    batch_ngrams_seen = int(ngrams_seen)
            total_ngrams_seen += batch_ngrams_seen
            # Naive first-k stops once every shard has filled its own slots. Shards that
            # are still accepting new ngrams keep the scan going.
            if not continue_after_capacity and all(
                state.current_size >= state.counts.shape[0] for state in states
            ):
                break

    ngrams = np.concatenate([state.ngs[: state.current_size] for state in states])
    approximate_counts = np.concatenate(
        [state.counts[: state.current_size] for state in states]
    )
    ascending_count_order = np.argsort(approximate_counts, kind="stable")
    return NgramSummary(
        ngrams=ngrams[ascending_count_order],
        approximate_counts=approximate_counts[ascending_count_order],
        total_ngrams_seen=total_ngrams_seen,
        hash_collisions_skipped=sum(state.collisions for state in states),
    )


def capacity_limited_ngram_summary(
    tokenized_texts: Iterable[NDArray[T_Token]],
    max_ngram_length: int = 5,
    max_unique_ngrams: int = 10_000_000,
    max_ngrams_per_document: int | None = None,
    continue_after_capacity: bool = False,
    random_seed: int | None = None,
    num_shards: int = 1,
) -> NgramSummary[T_Token]:
    """Track exact counts for up to `max_unique_ngrams` distinct ngrams.

    New ngrams are inserted until the fixed capacity is reached. Once full, the
    summary either stops immediately or continues scanning later documents while
    ignoring unseen ngrams and still counting tracked ones.

    When `max_ngrams_per_document` is set, each document contributes at most that many
    randomly sampled ngram occurrences across all lengths from 1 to `max_ngram_length`.
    Shards share that one sample, so the cap applies to the document rather than to each
    shard. `random_seed` fixes the sample.

    If `num_shards` is greater than one, the ngram keyspace is split by hash into that
    many independent summaries, each with about `max_unique_ngrams // num_shards` slots,
    which are updated by parallel threads and then concatenated. Each shard keeps the
    first ngrams that hash to it, so the retained set differs from the unsharded
    first-k summary.
    """
    if max_unique_ngrams <= 0:
        raise ValueError("`max_unique_ngrams` must be positive.")
    if num_shards < 1:
        raise ValueError("`num_shards` must be at least 1.")
    if max_unique_ngrams < num_shards:
        raise ValueError("`max_unique_ngrams` must be at least `num_shards`.")
    if max_ngrams_per_document is not None and max_ngrams_per_document < 0:
        raise ValueError("`max_ngrams_per_document` must be non-negative.")

    tokenized_texts_iter = iter(tokenized_texts)
    try:
        first_doc = next(tokenized_texts_iter)
    except StopIteration:
        return NgramSummary(
            ngrams=np.empty((0, max_ngram_length), dtype=np.uint32),  # type: ignore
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
    if num_shards > 1:
        return _capacity_limited_summary_sharded(
            docs_for_processing,
            max_ngram_length=max_ngram_length,
            max_unique_ngrams=max_unique_ngrams,
            num_shards=num_shards,
            dtype=dtype,
            continue_after_capacity=continue_after_capacity,
            max_ngrams_per_document=max_ngrams_per_document,
            rng=rng,
        )

    empty_token_val = np.iinfo(dtype).max
    ng = np.full(max_ngram_length, empty_token_val, dtype=dtype)
    state = _new_capacity_limited_state(max_unique_ngrams, max_ngram_length, dtype)

    for tokens in docs_for_processing:
        if max_ngrams_per_document is None:
            hash_collisions, total_ngrams_seen, current_size, should_stop = (
                _capacity_limited_summary_single_document_update_jit(
                    tokens=tokens,
                    ng=ng,
                    ngram_hash_to_idx=state.ngram_hash_to_idx,
                    ngs=state.ngs,
                    counts=state.counts,
                    empty_token_val=empty_token_val,
                    current_size=state.current_size,
                    continue_after_capacity=continue_after_capacity,
                    shard_index=0,
                    num_shards=1,
                )
            )
        else:
            assert rng is not None
            sampled_flat_indices = _sample_ngram_indices(
                rng, len(tokens), max_ngram_length, max_ngrams_per_document
            )
            hash_collisions, total_ngrams_seen, current_size, should_stop = (
                _capacity_limited_summary_sampled_document_update_jit(
                    tokens=tokens,
                    sampled_flat_indices=sampled_flat_indices,
                    ng=ng,
                    ngram_hash_to_idx=state.ngram_hash_to_idx,
                    ngs=state.ngs,
                    counts=state.counts,
                    empty_token_val=empty_token_val,
                    current_size=state.current_size,
                    continue_after_capacity=continue_after_capacity,
                    shard_index=0,
                    num_shards=1,
                )
            )
        state.collisions += hash_collisions
        state.total_seen += total_ngrams_seen
        state.current_size = current_size
        if should_stop:
            break

    return state.to_summary()


@numba.njit(parallel=True, error_model="numpy")
def build_ngram_hash_to_idx_map(
    ngrams: NDArray[T_Token],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
) -> None:
    # Parallelized ngram hashing.
    nghs = np.empty(ngrams.shape[0], dtype=np.int64)
    for i in numba.prange(ngrams.shape[0]):
        nghs[i] = fnv1a_hash_array_to_int64(ngrams[i])

    # Non-parallelized dictionary construction.
    for i in range(nghs.shape[0]):
        ngram_hash_to_idx[nghs[i]] = np.uint32(i)


@numba.njit()
def update_ngram_counts(
    document_tokens: NDArray[T_Token],
    max_ngram_length: int,
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    counts: NDArray[np.uint32],
) -> None:
    empty_token_val = np.iinfo(document_tokens.dtype).max
    assert not np.any(document_tokens == empty_token_val), "reserved value"
    for ngram_length in range(1, max_ngram_length + 1):
        num_ngrams_of_this_len = len(document_tokens) - ngram_length + 1
        for i in range(num_ngrams_of_this_len):
            ng = np.full(max_ngram_length, empty_token_val, dtype=document_tokens.dtype)
            ng[:ngram_length] = document_tokens[i : i + ngram_length]
            ngh = fnv1a_hash_array_to_int64(ng)
            if ngh in ngram_hash_to_idx:
                idx = ngram_hash_to_idx[ngh]
                counts[idx] += 1


# Using `nogil=True` allows us to parallelize calls to this function across CPU cores
# using plain Python threads -- no multiprocessing required!
@numba.njit(nogil=True)
def sparse_count_unigram_in_document(
    tokens: NDArray[T_Token],
) -> tuple[NDArray[T_Token], NDArray[np.uint32]]:
    """Gets the indices and counts of the unique tokens in the document."""
    count_dict = NumbaTypedDict.empty(key_type=numba.int64, value_type=numba.uint32)
    for token in tokens:
        key = np.int64(token)
        if key in count_dict:
            count_dict[key] = np.uint32(count_dict[key] + np.uint32(1))
        else:
            count_dict[key] = np.uint32(1)
    idx_array = np.empty(len(count_dict), dtype=tokens.dtype)
    count_array = np.empty(len(count_dict), dtype=np.uint32)
    for i, (k, v) in enumerate(count_dict.items()):
        idx_array[i] = k
        count_array[i] = v
    return idx_array, count_array


# Using `nogil=True` allows us to parallelize calls to this function across CPU cores
# using plain Python threads -- no multiprocessing required!
@numba.njit(nogil=True)
def sparse_count_ngram_in_document(
    max_ngram_length: int,
    tokens: NDArray[T_Token],
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Gets the indices and counts of the ngrams in the document."""
    count_dict = NumbaTypedDict.empty(key_type=numba.uint32, value_type=numba.uint32)
    empty_token_val = np.iinfo(tokens.dtype).max
    assert not np.any(tokens == empty_token_val), "reserved value"
    ng = np.full(max_ngram_length, empty_token_val, dtype=tokens.dtype)
    for ngram_length in range(1, max_ngram_length + 1):
        num_ngrams_of_this_len = len(tokens) - ngram_length + 1
        for i in range(num_ngrams_of_this_len):
            ng[:] = empty_token_val
            ng[:ngram_length] = tokens[i : i + ngram_length]
            ngh = fnv1a_hash_array_to_int64(ng)
            if ngh in ngram_hash_to_idx:
                idx = ngram_hash_to_idx[ngh]
                if idx in count_dict:
                    count_dict[idx] = np.uint32(count_dict[idx] + np.uint32(1))
                else:
                    count_dict[idx] = np.uint32(1)
    idx_array = np.empty(len(count_dict), dtype=np.uint32)
    count_array = np.empty(len(count_dict), dtype=np.uint32)
    for i, (k, v) in enumerate(count_dict.items()):
        idx_array[i] = k
        count_array[i] = v
    return idx_array, count_array


_BowPair: TypeAlias = tuple[NDArray[np.integer[Any]], NDArray[np.uint32]]


def _get_bow_executor(max_workers: int) -> ThreadPoolExecutor:
    with _BOW_EXECUTOR_LOCK:
        pool = _BOW_EXECUTORS.get(max_workers)
        if pool is None:
            pool = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="luxical-bow"
            )
            _BOW_EXECUTORS[max_workers] = pool
        return pool


def _iter_bow_pairs(
    tokenized_docs: Iterable[NDArray[T_Token]],
    count_doc: Callable[[NDArray[T_Token]], _BowPair],
    workers: int,
    chunk_size: int,
) -> Iterator[_BowPair]:
    if workers == 1:
        yield from map(count_doc, tokenized_docs)
        return
    pool = _get_bow_executor(workers)
    max_in_flight = workers * BOW_PREFETCH_CHUNKS_PER_WORKER
    doc_iter = iter(tokenized_docs)

    def _count_chunk(docs: list[NDArray[T_Token]]) -> list[_BowPair]:
        return [count_doc(d) for d in docs]

    pending: deque[Future[list[_BowPair]]] = deque()
    try:
        while True:
            while len(pending) < max_in_flight:
                chunk = list(islice(doc_iter, chunk_size))
                if not chunk:
                    break
                pending.append(pool.submit(_count_chunk, chunk))
            if not pending:
                break
            yield from pending.popleft().result()
    finally:
        for fut in pending:
            fut.cancel()


def _build_bow_matrix(
    tokenized_docs: Iterable[NDArray[T_Token]],
    count_doc: Callable[[NDArray[T_Token]], _BowPair],
    *,
    vocab_size: int,
    num_workers: int,
    worker_chunksize: int,
    progress_bar: bool,
    size_hint: int | None,
) -> sp.csr_matrix:
    workers = numba.get_num_threads() if num_workers == -1 else num_workers
    if workers < 1 or worker_chunksize < 1:
        raise ValueError("num_workers must be -1 or >= 1 and worker_chunksize >= 1.")
    if size_hint is None and hasattr(tokenized_docs, "__len__"):
        size_hint = len(tokenized_docs)  # type: ignore[arg-type]

    offset = 0
    values_chunks: list[NDArray[np.uint32]] = []
    j_indices_chunks: list[NDArray[np.integer[Any]]] = []
    indptr: list[int] = [0]
    with ExitStack() as stack:
        pbar = (
            stack.enter_context(
                tqdm(desc="BoW", unit="seq", unit_scale=True, total=size_hint)
            )
            if progress_bar
            else None
        )
        pbar_tok = (
            stack.enter_context(tqdm(unit="token", position=1, unit_scale=True))
            if progress_bar
            else None
        )
        for indices, counts in _iter_bow_pairs(
            tokenized_docs, count_doc, workers, worker_chunksize
        ):
            j_indices_chunks.append(indices)
            values_chunks.append(counts)
            offset += len(indices)
            indptr.append(offset)
            if pbar is not None and pbar_tok is not None:
                pbar.update()
                pbar_tok.update(counts.sum())

    if not j_indices_chunks:
        return sp.csr_matrix((0, vocab_size), dtype=np.uint32)
    j_indices = np.concatenate(j_indices_chunks)
    values = np.concatenate(values_chunks)
    return sp.csr_matrix(
        (values, j_indices, indptr), shape=(len(indptr) - 1, vocab_size)
    )


def bow_matrix_ngrams(
    tokenized_docs: Iterable[NDArray[T_Token]],
    max_ngram_length: int,
    ngram_hash_to_idx: NumbaTypedDict[np.int64, np.uint32],
    num_workers: int = -1,
    worker_chunksize: int = 8,
    progress_bar: bool = True,
    size_hint: int | None = None,
) -> sp.csr_matrix:
    """Create a CSR sparse matrix of ngram counts."""
    return _build_bow_matrix(
        tokenized_docs,
        lambda tokens: sparse_count_ngram_in_document(
            max_ngram_length=max_ngram_length,
            tokens=tokens,
            ngram_hash_to_idx=ngram_hash_to_idx,
        ),
        vocab_size=len(ngram_hash_to_idx),
        num_workers=num_workers,
        worker_chunksize=worker_chunksize,
        progress_bar=progress_bar,
        size_hint=size_hint,
    )


def bow_matrix_unigrams(
    tokenized_docs: Iterable[NDArray[T_Token]],
    vocab_size: int,
    num_workers: int = -1,
    progress_bar: bool = True,
    worker_chunksize: int = 8,
    size_hint: int | None = None,
) -> sp.csr_matrix:
    """Create a CSR sparse matrix of unigram counts."""
    return _build_bow_matrix(
        tokenized_docs,
        sparse_count_unigram_in_document,
        vocab_size=vocab_size,
        num_workers=num_workers,
        worker_chunksize=worker_chunksize,
        progress_bar=progress_bar,
        size_hint=size_hint,
    )


@numba.njit(error_model="numpy", inline="always")
def fnv1a_hash_array_to_int64(ndarray: NDArray[T_Token]) -> np.int64:
    """A fast hash function which can be called from within `numba.njit()` to hash
    numpy arrays.

    Reference: https://en.wikipedia.org/wiki/Fowler–Noll–Vo_hash_function
    """
    FNV_OFFSET_BASIS_64 = np.uint64(14695981039346656037)
    FNV_PRIME_64 = np.uint64(1099511628211)
    byte_view = ndarray.ravel().view(np.uint8)
    hash_val = FNV_OFFSET_BASIS_64
    for byte_val in byte_view:
        hash_val ^= np.uint64(byte_val)
        hash_val *= FNV_PRIME_64
    return np.int64(hash_val)
