from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Iterable

import numba
import numpy as np
import torch
from numba.typed import Dict as NumbaTypedDict
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from luxical.ngrams import bow_matrix_ngrams


@dataclass(frozen=True)
class LexicalFeatureExtractor:
    vocabulary_ngrams: NDArray[np.integer[Any]]
    ngram_index_by_hash: NumbaTypedDict[np.int64, np.uint32]
    idf_values: NDArray[np.float32]

    @property
    def max_ngram_length(self) -> int:
        return int(self.vocabulary_ngrams.shape[1])

    @cached_property
    def unpacked_ngram_map(self) -> tuple[NDArray[np.int64], NDArray[np.uint32]]:
        from luxical.checkpoints import unpack_integer_dict

        return unpack_integer_dict(self.ngram_index_by_hash)

    def __repr__(self) -> str:
        n = int(self.vocabulary_ngrams.shape[0])
        w = int(self.max_ngram_length)
        idf_lo = float(np.min(self.idf_values))
        idf_hi = float(np.max(self.idf_values))
        return (
            f"LexicalFeatureExtractor("
            f"vocab_size={n}, max_ngram_length={w}, "
            f"idf_lo={idf_lo:.3g}, idf_hi={idf_hi:.3g}"
            f")"
        )

    def compute_bow(
        self,
        tokenized_documents: Iterable[NDArray[np.uint32]],
    ) -> csr_matrix:
        return bow_matrix_ngrams(
            tokenized_docs=tokenized_documents,
            max_ngram_length=self.max_ngram_length,
            ngram_hash_to_idx=self.ngram_index_by_hash,
            progress_bar=False,
        )

    def transform(
        self,
        tokenized_documents: Iterable[NDArray[np.uint32]],
    ) -> torch.Tensor:
        bow_matrix = self.compute_bow(tokenized_documents=tokenized_documents)
        bow_data = np.asarray(bow_matrix.data, dtype=np.int64)
        bow_indices = np.asarray(bow_matrix.indices, dtype=np.int64)
        bow_indptr = np.asarray(bow_matrix.indptr, dtype=np.int64)
        tfidf_data = np.empty_like(bow_data, dtype=np.float32)
        _fast_tfidf_transform(
            tfidf_data=tfidf_data,
            bow_data=bow_data,
            bow_indices=bow_indices,
            bow_indptr=bow_indptr,
            idf_values=self.idf_values,
        )
        return torch.sparse_csr_tensor(
            crow_indices=torch.from_numpy(bow_indptr),
            col_indices=torch.from_numpy(bow_indices),
            values=torch.from_numpy(tfidf_data),
            size=bow_matrix.shape,
        )


@numba.njit(error_model="numpy", parallel=True, nogil=True)
def _fast_tfidf_transform(
    bow_data: NDArray[np.integer[Any]],
    bow_indices: NDArray[np.integer[Any]],
    bow_indptr: NDArray[np.integer[Any]],
    idf_values: NDArray[np.floating[Any]],
    tfidf_data: NDArray[np.floating[Any]],
    l2_normalize: bool = True,
) -> None:
    """Fast and memory-efficient TF-IDF transformation of a CSR matrix."""
    num_rows = bow_indptr.shape[0] - 1
    for row_index in numba.prange(num_rows):
        start, end = bow_indptr[row_index], bow_indptr[row_index + 1]
        row_tfidf = tfidf_data[start:end]
        row_bow = bow_data[start:end]
        row_indices = bow_indices[start:end]

        l2_norm_sq = 0.0
        for value_index in range(row_bow.shape[0]):
            weighted_value = row_bow[value_index] * idf_values[row_indices[value_index]]
            row_tfidf[value_index] = weighted_value
            l2_norm_sq += weighted_value * weighted_value

        if l2_normalize and l2_norm_sq > 0.0:
            row_tfidf /= np.sqrt(l2_norm_sq)
