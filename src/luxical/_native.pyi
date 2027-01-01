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
ShardedCsrWithTokensTuple = tuple[
    NDArray[np.int64],
    NDArray[np.float32],
    NDArray[np.int64],
    list[int],
    list[int],
    NDArray[np.uint32] | None,
    NDArray[np.int64] | None,
]

TextInput = pa.StringArray | pa.LargeStringArray | pa.ChunkedArray | Sequence[str]

class ArrowTokenizer:
    def __init__(self, json_content: str) -> None: ...
    def to_str(self) -> str: ...
    def tokenize(
        self,
        texts: TextInput,
        add_special_tokens: bool = True,
        truncate_max_length: int | None = None,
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
        texts: TextInput,
        tier_specs: Sequence[TierSpecTuple],
        add_special_tokens: bool = False,
        return_tokens: bool = False,
    ) -> ShardedCsrWithTokensTuple: ...
    def flat_tokens_to_sharded_csr(
        self,
        flat_tokens: NDArray[np.uint32],
        doc_offsets: NDArray[np.int64],
        tier_specs: Sequence[TierSpecTuple],
    ) -> ShardedCsrTuple: ...

class SpaceSavingAccumulator:
    def __init__(
        self,
        max_ngram_length: int,
        num_top_items: int,
        num_shards: int = 1,
        max_ngrams_per_document: int | None = None,
        random_seed: int = 0,
    ) -> None: ...
    def update_batch(
        self,
        flat_tokens: NDArray[np.uint32],
        doc_offsets: NDArray[np.int64],
    ) -> None: ...
    def update_texts(
        self,
        tokenizer: ArrowTokenizer,
        texts: TextInput,
        add_special_tokens: bool = False,
    ) -> int: ...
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
def uniform_scalar_quantize_u8(
    emb_matrix: NDArray[np.float32],
    limit: float,
) -> NDArray[np.uint8]: ...
def gather_sharded_rows(
    offsets: NDArray[np.int64],
    indices: NDArray[np.int64],
    values: NDArray[np.float32],
    row_indices: NDArray[np.int64],
    num_shards: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]: ...
def embedding_bag_u8_cpu(
    qweight: NDArray[np.uint8],
    scales: NDArray[np.float32],
    biases: NDArray[np.float32],
    indices: NDArray[np.int64],
    offsets: NDArray[np.int64],
    weights: NDArray[np.float32],
) -> NDArray[np.float32]: ...
def sequence_encoder_cpu(
    featurizer: NativeFeaturizer | None,
    flat_tokens: NDArray[np.uint32],
    doc_offsets: NDArray[np.int64],
    unigram_vidx: NDArray[np.int32],
    qtable: NDArray[np.uint8],
    scales: NDArray[np.float32],
    biases: NDArray[np.float32],
    proj_bias: NDArray[np.float32],
    oov_row: NDArray[np.float32],
    state_dim: int,
    max_ngram_length: int = 0,
    max_tokens: int | None = None,
    num_threads: int = 0,
    total_vocab: int | None = None,
) -> NDArray[np.float32]: ...
