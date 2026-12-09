from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Iterable

import numpy as np
import pyarrow as pa
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from luxical._native import NativeFeaturizer, hash_ngrams


def flatten_tokenized_documents(
    tokenized_documents: pa.LargeListArray | Iterable[NDArray[np.uint32]],
) -> tuple[NDArray[np.uint32], NDArray[np.int64]]:
    """Pack tokenized documents into contiguous `(flat_tokens, doc_offsets)` buffers."""
    if isinstance(tokenized_documents, pa.LargeListArray):
        arrow_tokens: Any = tokenized_documents
        if arrow_tokens.null_count == 0:
            values = np.asarray(
                arrow_tokens.values.to_numpy(zero_copy_only=False),
                dtype=np.uint32,
            )
            offsets = np.asarray(
                arrow_tokens.offsets.to_numpy(zero_copy_only=False),
                dtype=np.int64,
            )
            return np.ascontiguousarray(values), np.ascontiguousarray(offsets)
        # Fallback when list entries contain Arrow nulls so masked tokens are skipped.
        tokenized_documents = [
            np.empty(0, dtype=np.uint32)
            if item is None
            else np.asarray(item, dtype=np.uint32)
            for item in arrow_tokens.to_numpy(zero_copy_only=False)
        ]

    docs = [np.ascontiguousarray(doc, dtype=np.uint32) for doc in tokenized_documents]
    if not docs:
        return np.empty(0, dtype=np.uint32), np.zeros(1, dtype=np.int64)
    offsets = np.empty(len(docs) + 1, dtype=np.int64)
    offsets[0] = 0
    cursor = 0
    for i, doc in enumerate(docs):
        if doc.ndim != 1:
            raise ValueError(
                f"Each tokenized document must be 1D, got shape {doc.shape}."
            )
        cursor += int(doc.shape[0])
        offsets[i + 1] = cursor
    flat_tokens = np.concatenate(docs) if cursor > 0 else np.empty(0, dtype=np.uint32)
    return np.ascontiguousarray(flat_tokens, dtype=np.uint32), offsets


@dataclass(frozen=True)
class LexicalFeatureExtractor:
    vocabulary_ngrams: NDArray[np.integer[Any]]
    ngram_keys: NDArray[np.int64]
    ngram_values: NDArray[np.uint32]
    idf_values: NDArray[np.float32]

    def __post_init__(self) -> None:
        if self.ngram_keys.ndim != 1 or self.ngram_values.ndim != 1:
            raise ValueError("ngram_keys and ngram_values must be 1D arrays.")
        if self.ngram_keys.shape != self.ngram_values.shape:
            raise ValueError("ngram_keys and ngram_values must have matching shapes.")
        if self.vocabulary_ngrams.ndim != 2:
            raise ValueError("vocabulary_ngrams must be a 2D array.")
        if self.idf_values.shape != (self.vocabulary_ngrams.shape[0],):
            raise ValueError(
                "idf_values length must match vocabulary_ngrams row count."
            )

    @classmethod
    def from_vocabulary_ngrams(
        cls,
        vocabulary_ngrams: NDArray[np.integer[Any]],
        idf_values: NDArray[np.float32],
    ) -> LexicalFeatureExtractor:
        ngrams_u32 = np.ascontiguousarray(vocabulary_ngrams, dtype=np.uint32)
        keys = hash_ngrams(ngrams_u32)
        values = np.arange(ngrams_u32.shape[0], dtype=np.uint32)
        return cls(
            vocabulary_ngrams=ngrams_u32,
            ngram_keys=keys,
            ngram_values=values,
            idf_values=np.ascontiguousarray(idf_values, dtype=np.float32),
        )

    @property
    def vocab_size(self) -> int:
        return int(self.vocabulary_ngrams.shape[0])

    @property
    def max_ngram_length(self) -> int:
        return int(self.vocabulary_ngrams.shape[1])

    @property
    def unpacked_ngram_map(self) -> tuple[NDArray[np.int64], NDArray[np.uint32]]:
        return self.ngram_keys, self.ngram_values

    @cached_property
    def native_featurizer(self) -> NativeFeaturizer:
        return NativeFeaturizer(
            np.ascontiguousarray(self.ngram_keys, dtype=np.int64),
            np.ascontiguousarray(self.ngram_values, dtype=np.uint32),
            np.ascontiguousarray(self.idf_values, dtype=np.float32),
            self.max_ngram_length,
        )

    def __repr__(self) -> str:
        n = self.vocab_size
        w = self.max_ngram_length
        idf_lo = float(np.min(self.idf_values)) if n > 0 else 0.0
        idf_hi = float(np.max(self.idf_values)) if n > 0 else 0.0
        return (
            f"LexicalFeatureExtractor("
            f"vocab_size={n}, max_ngram_length={w}, "
            f"idf_lo={idf_lo:.3g}, idf_hi={idf_hi:.3g}"
            f")"
        )

    def compute_bow(
        self,
        tokenized_documents: pa.LargeListArray | Iterable[NDArray[np.uint32]],
    ) -> csr_matrix:
        flat_tokens, doc_offsets = flatten_tokenized_documents(tokenized_documents)
        indptr, indices, counts = self.native_featurizer.bow_from_flat_tokens(
            flat_tokens, doc_offsets
        )
        return csr_matrix(
            (counts, indices, indptr),
            shape=(len(indptr) - 1, self.vocab_size),
        )

    def transform(
        self,
        tokenized_documents: pa.LargeListArray | Iterable[NDArray[np.uint32]],
    ) -> torch.Tensor:
        flat_tokens, doc_offsets = flatten_tokenized_documents(tokenized_documents)
        indptr, indices, tfidf_data = self.native_featurizer.tfidf_from_flat_tokens(
            flat_tokens, doc_offsets
        )
        return torch.sparse_csr_tensor(
            crow_indices=torch.from_numpy(indptr),
            col_indices=torch.from_numpy(indices),
            values=torch.from_numpy(tfidf_data),
            size=(len(indptr) - 1, self.vocab_size),
        )
