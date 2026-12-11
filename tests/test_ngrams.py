import uuid

import fsspec
import numpy as np
import pytest
from collections import Counter
from typing import Any

import luxical.ngrams as ngrams_module
from luxical.ngrams import (
    NgramSummary,
    bow_matrix_ngrams,
    bow_matrix_unigrams,
    capacity_limited_ngram_summary,
    merge_summaries,
    space_saving_ngram_summary,
)

SHARD_TEST_VOCAB_SIZE = 60
SHARD_TEST_HOT_TOKEN_COUNT = 100


def _summary_counts_dict(
    summary: NgramSummary[Any],
) -> dict[tuple[int, ...], int]:
    return {
        tuple(int(token) for token in ng): int(count)
        for ng, count in zip(summary.ngrams.tolist(), summary.approximate_counts)
    }


def _all_ngram_occurrences(
    tokens: np.ndarray,
    max_ngram_length: int,
) -> list[tuple[int, ...]]:
    dtype = tokens.dtype
    pad_val = np.iinfo(dtype).max
    ngrams: list[tuple[int, ...]] = []
    for ngram_length in range(1, max_ngram_length + 1):
        num_ngrams_of_this_len = len(tokens) - ngram_length + 1
        for i in range(num_ngrams_of_this_len):
            ngram = np.full(max_ngram_length, pad_val, dtype=dtype)
            ngram[:ngram_length] = tokens[i : i + ngram_length]
            ngrams.append(tuple(int(token) for token in ngram))
    return ngrams


@pytest.mark.parametrize("num_shards", [1, 3])
def test_space_saving_ngram_summary_basic(num_shards: int) -> None:
    """Test basic functionality with a simple case where counts are exact."""
    tokenized_texts = [
        np.array([1, 2, 3, 1, 2, 4], dtype=np.uint16),
        np.array([1, 2, 3, 5, 6, 7], dtype=np.uint16),
    ]
    max_ngram_length = 2
    # Set num_top_items high enough to get exact counts. There are 14 unique ngrams.
    summary = space_saving_ngram_summary(
        tokenized_texts,
        max_ngram_length=max_ngram_length,
        num_top_items=50,
        num_shards=num_shards,
    )

    # Determine the padding value used
    dtype = tokenized_texts[0].dtype
    pad_val = np.iinfo(dtype).max

    # Calculate expected counts
    all_ngrams = []
    for doc in tokenized_texts:
        # 1-grams
        for i in range(len(doc)):
            ngram = np.full(max_ngram_length, pad_val, dtype=dtype)
            ngram[0] = doc[i]
            all_ngrams.append(tuple(ngram))
        # 2-grams
        for i in range(len(doc) - max_ngram_length + 1):
            ngram = np.full(max_ngram_length, pad_val, dtype=dtype)
            ngram[:max_ngram_length] = doc[i : i + max_ngram_length]
            all_ngrams.append(tuple(ngram))

    expected_counts = Counter(all_ngrams)

    # Format summary results for comparison
    assert _summary_counts_dict(summary) == expected_counts
    assert summary.total_ngrams_seen == sum(expected_counts.values())
    assert np.all(np.diff(summary.approximate_counts) >= 0)


def test_space_saving_ngram_summary_empty_input():
    """Test behavior with empty input."""
    summary = space_saving_ngram_summary([], max_ngram_length=5, num_top_items=10)
    assert summary.ngrams.shape[0] == 0
    assert summary.approximate_counts.shape[0] == 0
    assert summary.total_ngrams_seen == 0
    assert summary.hash_collisions_skipped == 0


def test_space_saving_ngram_summary_num_top_items():
    """Test if `num_top_items` is respected."""
    tokenized_texts = [np.arange(20) for _ in range(5)]
    # There are more than 10 unique ngrams.
    summary = space_saving_ngram_summary(
        tokenized_texts, max_ngram_length=2, num_top_items=10
    )
    assert summary.ngrams.shape[0] <= 10


@pytest.mark.parametrize("num_shards", [1, 3])
def test_space_saving_ngram_summary_of_empty_documents_has_no_rows(
    num_shards: int,
) -> None:
    max_ngram_length = 3
    summary = space_saving_ngram_summary(
        [np.array([], dtype=np.uint32)],
        max_ngram_length=max_ngram_length,
        num_top_items=10,
        num_shards=num_shards,
    )
    assert summary.ngrams.shape == (0, max_ngram_length)
    assert summary.approximate_counts.shape == (0,)
    assert summary.total_ngrams_seen == 0
    assert summary.hash_collisions_skipped == 0


@pytest.mark.parametrize("num_shards,num_top_items", [(2, 60), (3, 61)])
def test_sharded_space_saving_keeps_the_space_saving_guarantees(
    num_shards: int,
    num_top_items: int,
) -> None:
    max_ngram_length = 3
    documents = [
        np.arange(SHARD_TEST_VOCAB_SIZE, dtype=np.uint32),
        np.zeros(SHARD_TEST_HOT_TOKEN_COUNT, dtype=np.uint32),
    ]

    summary = space_saving_ngram_summary(
        documents,
        max_ngram_length=max_ngram_length,
        num_top_items=num_top_items,
        num_shards=num_shards,
    )

    expected = Counter(
        ngram
        for document in documents
        for ngram in _all_ngram_occurrences(document, max_ngram_length)
    )
    total_ngrams = sum(expected.values())
    assert summary.total_ngrams_seen == total_ngrams
    assert summary.hash_collisions_skipped == 0
    assert summary.ngrams.shape[0] == num_top_items
    assert np.all(np.diff(summary.approximate_counts) >= 0)

    # Counts are never underestimated.
    approximate_counts = _summary_counts_dict(summary)
    assert all(count >= expected[ngram] for ngram, count in approximate_counts.items())
    # An ngram this frequent is guaranteed a slot in whichever shard it hashes to. The
    # factor of two leaves room for shards receiving uneven shares of the stream.
    frequent_ngrams = [
        ngram
        for ngram, count in expected.items()
        if count > 2 * total_ngrams / num_top_items
    ]
    assert frequent_ngrams
    assert all(ngram in approximate_counts for ngram in frequent_ngrams)


def test_sharded_space_saving_ignores_how_documents_are_batched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    max_ngram_length = 3
    documents = [np.arange(SHARD_TEST_VOCAB_SIZE, dtype=np.uint32)] * 3
    kwargs = dict(max_ngram_length=max_ngram_length, num_top_items=60, num_shards=3)

    one_batch = space_saving_ngram_summary(documents, **kwargs)
    monkeypatch.setattr(
        ngrams_module, "SHARD_BATCH_TOKEN_BUDGET", SHARD_TEST_VOCAB_SIZE
    )
    many_batches = space_saving_ngram_summary(documents, **kwargs)
    np.testing.assert_array_equal(one_batch.ngrams, many_batches.ngrams)
    np.testing.assert_array_equal(
        one_batch.approximate_counts, many_batches.approximate_counts
    )
    assert one_batch.total_ngrams_seen == many_batches.total_ngrams_seen


def test_space_saving_ngram_summary_validates_shard_arguments() -> None:
    documents = [np.arange(5, dtype=np.uint32)]
    with pytest.raises(ValueError, match="num_shards"):
        space_saving_ngram_summary(documents, num_top_items=10, num_shards=0)
    with pytest.raises(ValueError, match="num_top_items"):
        space_saving_ngram_summary(documents, num_top_items=2, num_shards=3)


def test_space_saving_ngram_summary_reinserts_evicted_minimum_ngram() -> None:
    """Token 2 is evicted while it is the only ngram at the lowest count, then seen again."""
    summary = space_saving_ngram_summary(
        [np.array([1, 1, 2, 3, 2], dtype=np.uint32)],
        max_ngram_length=1,
        num_top_items=2,
    )
    assert summary.hash_collisions_skipped == 0
    assert summary.total_ngrams_seen == 5
    # On return it inherits the evicted minimum count of 2 and adds one.
    assert _summary_counts_dict(summary) == {(1,): 2, (2,): 3}


def test_docs_shorter_than_max_ngram_length() -> None:
    """Test documents that are shorter than max_ngram_length."""
    tokenized_texts = [
        np.array([1, 2]),
        np.array([3, 4, 5]),
    ]
    summary = space_saving_ngram_summary(
        tokenized_texts, max_ngram_length=5, num_top_items=10
    )
    # The summary should not be empty
    assert summary.ngrams.shape[0] > 0
    # 2 + 1 ngrams in the first document and 3 + 2 + 1 in the second.
    assert summary.total_ngrams_seen == 9


def test_ngram_summary_merge():
    """Test merging two NgramSummary objects with exact counts."""
    tokenized_texts1 = [
        np.array([1, 2, 3, 1, 2, 4], dtype=np.uint16),
    ]
    tokenized_texts2 = [
        np.array([1, 2, 3, 5, 6, 7], dtype=np.uint16),
    ]
    max_ngram_length = 2
    num_top_items = 50  # High enough to get exact counts

    summary1 = space_saving_ngram_summary(
        tokenized_texts1,
        max_ngram_length=max_ngram_length,
        num_top_items=num_top_items,
    )
    summary2 = space_saving_ngram_summary(
        tokenized_texts2,
        max_ngram_length=max_ngram_length,
        num_top_items=num_top_items,
    )

    merged_summary = merge_summaries([summary1, summary2], num_top_items=num_top_items)

    combined_texts = tokenized_texts1 + tokenized_texts2
    expected_summary = space_saving_ngram_summary(
        combined_texts,
        max_ngram_length=max_ngram_length,
        num_top_items=num_top_items,
    )

    assert merged_summary.total_ngrams_seen == expected_summary.total_ngrams_seen
    assert (
        merged_summary.hash_collisions_skipped
        == expected_summary.hash_collisions_skipped
    )

    assert _summary_counts_dict(merged_summary) == _summary_counts_dict(
        expected_summary
    )


def test_ngram_summary_merge_truncation():
    """Test that merging correctly truncates to `num_top_items`."""
    ngrams1 = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=np.uint16)
    counts1 = np.array([10, 9, 3, 2, 1], dtype=np.int64)
    summary1 = NgramSummary(
        ngrams=ngrams1,
        approximate_counts=counts1,
        total_ngrams_seen=np.sum(counts1).item(),
        hash_collisions_skipped=0,
    )

    ngrams2 = np.array(
        [[11, 12], [13, 14], [15, 16], [17, 18], [19, 20]], dtype=np.uint16
    )
    counts2 = np.array([8, 7, 6, 5, 4], dtype=np.int64)
    summary2 = NgramSummary(
        ngrams=ngrams2,
        approximate_counts=counts2,
        total_ngrams_seen=np.sum(counts2).item(),
        hash_collisions_skipped=0,
    )

    merged_summary = merge_summaries([summary1, summary2], num_top_items=5)

    assert merged_summary.ngrams.shape[0] == 5

    expected_top_counts = {
        (1, 2): 10,
        (3, 4): 9,
        (11, 12): 8,
        (13, 14): 7,
        (15, 16): 6,
    }

    assert _summary_counts_dict(merged_summary) == expected_top_counts
    assert (
        merged_summary.total_ngrams_seen
        == summary1.total_ngrams_seen + summary2.total_ngrams_seen
    )


def test_ngram_summary_save_load_remote_path():
    """Round-trip ``save_npz`` / ``load_npz`` via fsspec (``open_binary_path``)."""
    summary = NgramSummary(
        ngrams=np.array([[1, 2], [3, 4]], dtype=np.uint16),
        approximate_counts=np.array([10, 20], dtype=np.int64),
        total_ngrams_seen=30,
        hash_collisions_skipped=1,
    )

    remote_path = f"memory://luxical/test-summary-{uuid.uuid4().hex}.npz"
    try:
        summary.save_npz(remote_path)
        loaded_summary = NgramSummary.load_npz(remote_path)
    finally:
        fs, key = fsspec.url_to_fs(remote_path)
        if fs.exists(key):
            fs.rm(key)

    np.testing.assert_array_equal(loaded_summary.ngrams, summary.ngrams)
    np.testing.assert_array_equal(
        loaded_summary.approximate_counts, summary.approximate_counts
    )
    assert loaded_summary.total_ngrams_seen == summary.total_ngrams_seen
    assert loaded_summary.hash_collisions_skipped == summary.hash_collisions_skipped


def test_ngram_summary_save_load_local_path_roundtrip(tmp_path) -> None:
    path = tmp_path / "summary.npz"
    summary = NgramSummary(
        ngrams=np.array([[1, 2]], dtype=np.uint32),
        approximate_counts=np.array([5], dtype=np.int64),
        total_ngrams_seen=100,
        hash_collisions_skipped=2,
    )
    summary.save_npz(path)
    loaded = NgramSummary.load_npz(path)
    np.testing.assert_array_equal(loaded.ngrams, summary.ngrams)
    np.testing.assert_array_equal(loaded.approximate_counts, summary.approximate_counts)
    assert loaded.total_ngrams_seen == summary.total_ngrams_seen
    assert loaded.hash_collisions_skipped == summary.hash_collisions_skipped


def test_capacity_limited_ngram_summary_basic():
    tokenized_texts = [
        np.array([1, 2, 3, 1, 2, 4], dtype=np.uint16),
        np.array([1, 2, 3, 5, 6, 7], dtype=np.uint16),
    ]
    max_ngram_length = 2

    summary = capacity_limited_ngram_summary(
        tokenized_texts,
        max_ngram_length=max_ngram_length,
        max_unique_ngrams=50,
    )

    expected_counts = Counter()
    for doc in tokenized_texts:
        expected_counts.update(_all_ngram_occurrences(doc, max_ngram_length))

    assert _summary_counts_dict(summary) == expected_counts
    assert summary.total_ngrams_seen == sum(
        len(_all_ngram_occurrences(doc, 2)) for doc in tokenized_texts
    )


def test_capacity_limited_ngram_summary_stops_when_full():
    summary = capacity_limited_ngram_summary(
        [np.array([1, 2, 1, 2], dtype=np.uint16)],
        max_ngram_length=1,
        max_unique_ngrams=2,
    )

    assert _summary_counts_dict(summary) == {(1,): 1, (2,): 1}
    assert summary.total_ngrams_seen == 2


def test_capacity_limited_ngram_summary_can_continue_after_capacity():
    tokenized_texts = [
        np.array([1, 2, 1, 2], dtype=np.uint16),
        np.array([1, 3, 1, 3], dtype=np.uint16),
    ]

    summary = capacity_limited_ngram_summary(
        tokenized_texts,
        max_ngram_length=1,
        max_unique_ngrams=2,
        continue_after_capacity=True,
    )

    assert _summary_counts_dict(summary) == {(1,): 4, (2,): 2}
    assert summary.total_ngrams_seen == 8


def test_capacity_limited_ngram_summary_samples_per_document():
    tokenized_texts = [
        np.array([1, 2, 3, 4], dtype=np.uint16),
        np.array([4, 3, 2, 1], dtype=np.uint16),
    ]
    max_ngram_length = 2
    max_ngrams_per_document = 3
    random_seed = 7

    summary = capacity_limited_ngram_summary(
        tokenized_texts,
        max_ngram_length=max_ngram_length,
        max_unique_ngrams=20,
        max_ngrams_per_document=max_ngrams_per_document,
        random_seed=random_seed,
    )

    rng = np.random.default_rng(random_seed)
    expected_counts = Counter()
    expected_total_seen = 0
    for doc in tokenized_texts:
        all_ngrams = _all_ngram_occurrences(doc, max_ngram_length)
        sampled_indices = np.sort(
            rng.choice(
                len(all_ngrams),
                size=max_ngrams_per_document,
                replace=False,
            )
        )
        expected_counts.update(all_ngrams[int(i)] for i in sampled_indices)
        expected_total_seen += max_ngrams_per_document

    assert _summary_counts_dict(summary) == expected_counts
    assert summary.total_ngrams_seen == expected_total_seen


def _expected_capacity_limited_summary(
    documents: list[np.ndarray],
    *,
    max_ngram_length: int,
    max_unique_ngrams: int,
    num_shards: int,
    continue_after_capacity: bool,
) -> tuple[dict[tuple[int, ...], int], int]:
    """Independent spec for first-k tracking, including the per-shard split."""
    base_slots, extra_slots = divmod(max_unique_ngrams, num_shards)
    capacities = [
        base_slots + (shard_index < extra_slots) for shard_index in range(num_shards)
    ]
    occurrences: list[tuple[tuple[int, ...], int]] = []
    for document in documents:
        pad = int(np.iinfo(document.dtype).max)
        for ngram_length in range(1, max_ngram_length + 1):
            num_ngrams_of_this_len = len(document) - ngram_length + 1
            for start in range(max(num_ngrams_of_this_len, 0)):
                ngram = np.full(max_ngram_length, pad, dtype=document.dtype)
                ngram[:ngram_length] = document[start : start + ngram_length]
                ngram_hash = ngrams_module.fnv1a_hash_array_to_int64(ngram)
                shard = (
                    0
                    if num_shards == 1
                    else int(ngrams_module._shard_of_hash(ngram_hash, num_shards))
                )
                occurrences.append((tuple(int(token) for token in ngram), shard))

    counts: list[dict[tuple[int, ...], int]] = [dict() for _ in range(num_shards)]
    sizes = [0 for _ in range(num_shards)]
    stop_at = [len(occurrences) for _ in range(num_shards)]
    for shard_index, shard_counts in enumerate(counts):
        for position, (ngram, shard) in enumerate(occurrences):
            if shard != shard_index:
                continue
            if ngram in shard_counts:
                shard_counts[ngram] += 1
                continue
            if sizes[shard_index] < capacities[shard_index]:
                shard_counts[ngram] = 1
                sizes[shard_index] += 1
                if (
                    not continue_after_capacity
                    and sizes[shard_index] == capacities[shard_index]
                ):
                    stop_at[shard_index] = position + 1
                    break
                continue
            if not continue_after_capacity:
                stop_at[shard_index] = position + 1
                break

    merged: dict[tuple[int, ...], int] = {}
    for shard_counts in counts:
        merged.update(shard_counts)
    total_ngrams_seen = len(occurrences) if continue_after_capacity else max(stop_at)
    return merged, total_ngrams_seen


@pytest.mark.parametrize("num_shards", [1, 3, 4])
@pytest.mark.parametrize("continue_after_capacity", [False, True])
@pytest.mark.parametrize("max_unique_ngrams", [7, 200])
def test_capacity_limited_ngram_summary_follows_first_k_per_shard(
    num_shards: int,
    continue_after_capacity: bool,
    max_unique_ngrams: int,
) -> None:
    documents = [
        np.array([1, 2, 3, 1, 2, 4], dtype=np.uint16),
        np.array([], dtype=np.uint16),
        np.array([1, 2, 3, 5, 6, 7, 1], dtype=np.uint16),
        np.array([8], dtype=np.uint16),
    ]
    max_ngram_length = 3
    summary = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=max_ngram_length,
        max_unique_ngrams=max_unique_ngrams,
        continue_after_capacity=continue_after_capacity,
        num_shards=num_shards,
    )
    expected_counts, expected_total = _expected_capacity_limited_summary(
        documents,
        max_ngram_length=max_ngram_length,
        max_unique_ngrams=max_unique_ngrams,
        num_shards=num_shards,
        continue_after_capacity=continue_after_capacity,
    )

    assert _summary_counts_dict(summary) == expected_counts
    assert summary.total_ngrams_seen == expected_total
    assert summary.hash_collisions_skipped == 0
    assert summary.ngrams.shape[0] <= max_unique_ngrams
    assert np.all(np.diff(summary.approximate_counts) >= 0)


def test_sharded_capacity_limited_matches_unsharded_when_capacity_holds_everything() -> (
    None
):
    documents = [
        np.array([1, 2, 3, 1, 2, 4], dtype=np.uint32),
        np.array([1, 2, 3, 5, 6, 7], dtype=np.uint32),
        np.array([4, 4], dtype=np.uint32),
    ]
    unsharded = capacity_limited_ngram_summary(
        documents, max_ngram_length=2, max_unique_ngrams=100, num_shards=1
    )
    sharded = capacity_limited_ngram_summary(
        documents, max_ngram_length=2, max_unique_ngrams=100, num_shards=5
    )

    assert _summary_counts_dict(sharded) == _summary_counts_dict(unsharded)
    assert sharded.total_ngrams_seen == unsharded.total_ngrams_seen
    assert sharded.hash_collisions_skipped == 0


def test_sharded_capacity_limited_ignores_how_documents_are_batched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        np.arange(30, dtype=np.uint32),
        np.arange(30, 70, dtype=np.uint32),
        np.array([0, 1, 2, 3, 0], dtype=np.uint32),
    ]
    one_batch = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=3,
        max_unique_ngrams=40,
        num_shards=4,
        continue_after_capacity=False,
    )
    monkeypatch.setattr(ngrams_module, "SHARD_BATCH_TOKEN_BUDGET", 12)
    many_batches = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=3,
        max_unique_ngrams=40,
        num_shards=4,
        continue_after_capacity=False,
    )

    assert _summary_counts_dict(one_batch) == _summary_counts_dict(many_batches)
    assert one_batch.total_ngrams_seen == many_batches.total_ngrams_seen
    assert one_batch.hash_collisions_skipped == many_batches.hash_collisions_skipped


def test_sharded_capacity_limited_continue_after_capacity_ignores_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [np.arange(25, dtype=np.uint32), np.arange(25, dtype=np.uint32)]
    one_batch = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=2,
        max_unique_ngrams=16,
        num_shards=3,
        continue_after_capacity=True,
    )
    monkeypatch.setattr(ngrams_module, "SHARD_BATCH_TOKEN_BUDGET", 8)
    many_batches = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=2,
        max_unique_ngrams=16,
        num_shards=3,
        continue_after_capacity=True,
    )

    assert _summary_counts_dict(one_batch) == _summary_counts_dict(many_batches)
    assert one_batch.total_ngrams_seen == many_batches.total_ngrams_seen
    assert one_batch.ngrams.shape[0] == 16


def test_capacity_limited_ngram_summary_validates_shard_arguments() -> None:
    documents = [np.arange(5, dtype=np.uint32)]
    with pytest.raises(ValueError, match="num_shards"):
        capacity_limited_ngram_summary(documents, max_unique_ngrams=10, num_shards=0)
    with pytest.raises(ValueError, match="max_unique_ngrams"):
        capacity_limited_ngram_summary(documents, max_unique_ngrams=2, num_shards=3)
    with pytest.raises(ValueError, match="max_ngrams_per_document"):
        capacity_limited_ngram_summary(documents, max_ngrams_per_document=-1)


def test_space_saving_ngram_summary_validates_per_document_cap() -> None:
    documents = [np.arange(5, dtype=np.uint32)]
    with pytest.raises(ValueError, match="max_ngrams_per_document"):
        space_saving_ngram_summary(documents, max_ngrams_per_document=-1)


def test_per_document_ngram_cap_is_shared_across_summary_variants() -> None:
    documents = [
        np.array([1, 2, 3, 4, 5, 1, 2], dtype=np.uint32),
        np.array([4, 3, 2, 1, 8], dtype=np.uint32),
        np.array([], dtype=np.uint32),
        np.array([9, 9], dtype=np.uint32),
    ]
    reference = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=3,
        max_unique_ngrams=500,
        max_ngrams_per_document=4,
        random_seed=7,
    )
    variants = [
        capacity_limited_ngram_summary(
            documents,
            max_ngram_length=3,
            max_unique_ngrams=500,
            max_ngrams_per_document=4,
            random_seed=7,
            num_shards=3,
        ),
        space_saving_ngram_summary(
            documents,
            max_ngram_length=3,
            num_top_items=500,
            max_ngrams_per_document=4,
            random_seed=7,
        ),
        space_saving_ngram_summary(
            documents,
            max_ngram_length=3,
            num_top_items=500,
            max_ngrams_per_document=4,
            random_seed=7,
            num_shards=4,
        ),
    ]
    reference_counts = _summary_counts_dict(reference)
    for summary in variants:
        assert _summary_counts_dict(summary) == reference_counts
        assert summary.total_ngrams_seen == reference.total_ngrams_seen
        assert summary.hash_collisions_skipped == 0

    uncapped = capacity_limited_ngram_summary(
        documents, max_ngram_length=3, max_unique_ngrams=500
    )
    assert reference.total_ngrams_seen < uncapped.total_ngrams_seen


def test_sampled_sharded_summaries_ignore_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        np.arange(20, dtype=np.uint32),
        np.arange(10, 30, dtype=np.uint32),
    ]
    one_first_k = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=3,
        max_unique_ngrams=400,
        max_ngrams_per_document=5,
        random_seed=3,
        num_shards=3,
        continue_after_capacity=True,
    )
    one_space_saving = space_saving_ngram_summary(
        documents,
        max_ngram_length=3,
        num_top_items=400,
        max_ngrams_per_document=5,
        random_seed=3,
        num_shards=3,
    )
    monkeypatch.setattr(ngrams_module, "SHARD_BATCH_TOKEN_BUDGET", 7)
    many_first_k = capacity_limited_ngram_summary(
        documents,
        max_ngram_length=3,
        max_unique_ngrams=400,
        max_ngrams_per_document=5,
        random_seed=3,
        num_shards=3,
        continue_after_capacity=True,
    )
    many_space_saving = space_saving_ngram_summary(
        documents,
        max_ngram_length=3,
        num_top_items=400,
        max_ngrams_per_document=5,
        random_seed=3,
        num_shards=3,
    )

    assert _summary_counts_dict(one_first_k) == _summary_counts_dict(many_first_k)
    assert one_first_k.total_ngrams_seen == many_first_k.total_ngrams_seen
    assert _summary_counts_dict(one_space_saving) == _summary_counts_dict(
        many_space_saving
    )
    assert one_space_saving.total_ngrams_seen == many_space_saving.total_ngrams_seen


def test_max_ngrams_per_document_zero_counts_nothing() -> None:
    documents = [np.array([1, 2, 3], dtype=np.uint32)]
    summaries = [
        capacity_limited_ngram_summary(
            documents, max_ngrams_per_document=0, max_unique_ngrams=10
        ),
        capacity_limited_ngram_summary(
            documents,
            max_ngrams_per_document=0,
            max_unique_ngrams=10,
            num_shards=2,
        ),
        space_saving_ngram_summary(
            documents, max_ngrams_per_document=0, num_top_items=10
        ),
        space_saving_ngram_summary(
            documents, max_ngrams_per_document=0, num_top_items=10, num_shards=2
        ),
    ]
    for summary in summaries:
        assert summary.total_ngrams_seen == 0
        assert summary.ngrams.shape[0] == 0
        assert summary.hash_collisions_skipped == 0


def test_capacity_limited_ngram_summary_empty_input_with_shards() -> None:
    summary = capacity_limited_ngram_summary([], max_ngram_length=4, num_shards=4)
    assert summary.ngrams.shape[0] == 0
    assert summary.approximate_counts.shape[0] == 0
    assert summary.total_ngrams_seen == 0
    assert summary.hash_collisions_skipped == 0


def test_bow_matrix_respects_numba_threads_and_reuses_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = [np.array([i % 5, (i + 1) % 5, 2], dtype=np.uint32) for i in range(25)]
    ref_uni = bow_matrix_unigrams(docs, vocab_size=5, num_workers=1, progress_bar=False)
    ngram_map = ngrams_module.NumbaTypedDict.empty(
        key_type=ngrams_module.numba.int64, value_type=ngrams_module.numba.uint32
    )
    pad = np.iinfo(np.uint32).max
    for idx in range(5):
        ngram_map[
            ngrams_module.fnv1a_hash_array_to_int64(
                np.array([idx, pad], dtype=np.uint32)
            )
        ] = np.uint32(idx)
    ref_ng = bow_matrix_ngrams(
        docs,
        max_ngram_length=2,
        ngram_hash_to_idx=ngram_map,
        num_workers=1,
        progress_bar=False,
    )

    monkeypatch.setattr(ngrams_module.numba, "get_num_threads", lambda: 3)
    par_uni = bow_matrix_unigrams(
        (d for d in docs),
        vocab_size=5,
        num_workers=-1,
        worker_chunksize=4,
        progress_bar=False,
    )
    par_ng = bow_matrix_ngrams(
        (d for d in docs),
        max_ngram_length=2,
        ngram_hash_to_idx=ngram_map,
        num_workers=-1,
        worker_chunksize=4,
        progress_bar=False,
    )
    np.testing.assert_array_equal(par_uni.toarray(), ref_uni.toarray())
    np.testing.assert_array_equal(par_ng.toarray(), ref_ng.toarray())
    assert ngrams_module._get_bow_executor(3) is ngrams_module._BOW_EXECUTORS[3]
    empty_mat = bow_matrix_ngrams(
        [], max_ngram_length=2, ngram_hash_to_idx=ngram_map, progress_bar=False
    )
    assert empty_mat.shape == (0, 5) and empty_mat.data is not empty_mat.indices
