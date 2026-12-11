from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

__version__: str

TierSpecTuple = tuple[int, int]
ShardedCsrTuple = tuple[
    NDArray[np.int64],
    NDArray[np.float32],
    NDArray[np.int64],
    list[int],
    list[int],
]

class ArrowTokenizer:
    def __init__(self, json_content: str) -> None: ...
    def to_str(self) -> str: ...
    def tokenize(
        self,
        texts: pa.StringArray | pa.LargeStringArray | Sequence[str],
        add_special_tokens: bool = True,
    ) -> pa.LargeListArray: ...

class NativeFeaturizer:
    def __init__(
        self,
        ngram_keys: NDArray[np.int64],
        ngram_values: NDArray[np.uint32],
        idf_values: NDArray[np.float32],
        max_ngram_length: int,
    ) -> None: ...
    @property
    def vocab_size(self) -> int: ...
    @property
    def max_ngram_length(self) -> int: ...
    def bow_from_flat_tokens(
        self,
        flat_tokens: NDArray[np.uint32],
        doc_offsets: NDArray[np.int64],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.uint32]]: ...
    def tfidf_from_flat_tokens(
        self,
        flat_tokens: NDArray[np.uint32],
        doc_offsets: NDArray[np.int64],
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]: ...
    def texts_to_sharded_csr(
        self,
        tokenizer: ArrowTokenizer,
        texts: pa.StringArray | pa.LargeStringArray | Sequence[str],
        tier_specs: Sequence[TierSpecTuple],
        add_special_tokens: bool = False,
    ) -> ShardedCsrTuple: ...
    def flat_tokens_to_sharded_csr(
        self,
        flat_tokens: NDArray[np.uint32],
        doc_offsets: NDArray[np.int64],
        tier_specs: Sequence[TierSpecTuple],
    ) -> ShardedCsrTuple: ...

class NativeSpaceSavingSummary:
    def __init__(
        self,
        max_ngram_length: int,
        num_top_items: int,
        num_shards: int = 1,
    ) -> None: ...
    def update_batch(
        self,
        flat_tokens: NDArray[np.uint32],
        doc_offsets: NDArray[np.int64],
        sampled_flat_indices: NDArray[np.int64] | None = None,
        sampled_offsets: NDArray[np.int64] | None = None,
    ) -> None: ...
    def finish(
        self,
    ) -> tuple[NDArray[np.uint32], NDArray[np.int64], int, int]: ...

def hash_ngrams(ngrams: NDArray[np.uint32]) -> NDArray[np.int64]: ...
def merge_ngram_summaries(
    ngrams_list: Sequence[NDArray[np.uint32]],
    counts_list: Sequence[NDArray[np.int64]],
    num_top_items: int,
) -> tuple[NDArray[np.uint32], NDArray[np.int64], int]: ...
def shard_csr_tiers(
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
    values: NDArray[np.float32],
    tier_specs: Sequence[TierSpecTuple],
) -> ShardedCsrTuple: ...
