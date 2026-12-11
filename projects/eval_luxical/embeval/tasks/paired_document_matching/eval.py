"""Paired document matching evaluation."""

import logging
from collections import defaultdict
from collections.abc import Sequence

import numba
import numpy as np
import pandas as pd
import torch
from luxical.misc_utils import normalize_inplace
from numpy.typing import NDArray
from tqdm.auto import tqdm

from embeval._parquet_utils import (
    ParquetOrTable,
    pa_vector_column_to_np_matrix,
    resolve_schema,
    resolve_table,
    validate_embedding_column_schema,
    validate_string_column_schema,
)

logger = logging.getLogger(__name__)

DEFAULT_MATCHING_DEPTHS: tuple[int, ...] = (1, 10, 100, 1000, 10000)


def validate_paired_document_matching_embedding_schema(
    embedding_parquet: ParquetOrTable,
) -> None:
    schema, label = resolve_schema(embedding_parquet)
    validate_string_column_schema(schema, label, "original_document_id")
    validate_string_column_schema(schema, label, "document_id")
    validate_embedding_column_schema(schema, label, "embedding")


def symmetrical_dense_matching(
    emb: NDArray[np.float32],
    matching_depth: int,
    batch_size: int = 512,
    pbar_desc: str = "dense matching",
    show_progress: bool = True,
) -> NDArray[np.int64]:
    """Symmetrical dense matching excluding the query document itself."""
    n = emb.shape[0]
    if matching_depth >= n:
        raise ValueError(
            f"matching_depth must be less than the number of documents ({n:,})"
        )

    topk_indices_sorted = np.zeros((n, matching_depth), dtype=np.int64)
    with tqdm(total=n, desc=pbar_desc, unit="doc", disable=not show_progress) as pbar:
        for start_i in range(0, n, batch_size):
            end_i = min(start_i + batch_size, n)
            q_emb_slice = emb[start_i:end_i]
            scores_slice = q_emb_slice @ emb.T
            batch_indices = np.arange(end_i - start_i)
            scores_slice[batch_indices, start_i + batch_indices] = -np.inf
            topk = torch.topk(torch.from_numpy(scores_slice), matching_depth)
            topk_indices_sorted[start_i:end_i, :] = topk.indices.numpy()
            pbar.update(end_i - start_i)
    return topk_indices_sorted


@numba.njit(
    numba.bool_[:, :](numba.int64[:, :], numba.int64[:], numba.int64[:]),
    error_model="numpy",
    parallel=True,
)
def _check_contains_correct_indices(
    indices: NDArray[np.int64],
    correct_indices: NDArray[np.int64],
    depths: NDArray[np.int64],
) -> NDArray[np.bool_]:
    result = np.zeros((indices.shape[0], depths.shape[0]), dtype=np.bool_)
    for i in numba.prange(indices.shape[0]):
        for j in range(indices.shape[1]):
            if indices[i, j] == correct_indices[i]:
                for di, d in enumerate(depths):
                    result[i, di] = j < d
                break
    return result


def check_contains_correct_indices(
    indices: NDArray[np.int64],
    correct_indices: NDArray[np.int64],
    depths: Sequence[int],
) -> NDArray[np.bool_]:
    if not all(d <= indices.shape[1] for d in depths):
        raise ValueError(
            f"All depths must be at most the number of candidate matches ({indices.shape[1]:,}), but you provided depths: {depths}"
        )
    return _check_contains_correct_indices(indices, correct_indices, np.array(depths))


def get_partner_indices(
    original_document_ids: Sequence[str],
    document_ids: Sequence[str],
) -> NDArray[np.int64]:
    """Return the row index of each document's paired half.

    The paired document matching benchmark expects exactly two rows per original document.
    """
    if len(original_document_ids) != len(document_ids):
        raise ValueError(
            "original_document_ids and document_ids must have the same length"
        )

    if len(set(document_ids)) != len(document_ids):
        raise ValueError("document_id values must be unique")

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, original_document_id in enumerate(original_document_ids):
        grouped_indices[str(original_document_id)].append(idx)

    partner_indices = np.full(len(document_ids), -1, dtype=np.int64)
    for original_document_id, row_indices in grouped_indices.items():
        if len(row_indices) != 2:
            raise ValueError(
                "Each original_document_id must appear exactly twice for paired document matching, "
                f"but {original_document_id!r} appears {len(row_indices)} times."
            )

        first_index, second_index = row_indices
        if document_ids[first_index] == document_ids[second_index]:
            raise ValueError(
                "Rows sharing an original_document_id must have distinct document_id values"
            )

        partner_indices[first_index] = second_index
        partner_indices[second_index] = first_index

    return partner_indices


def evaluate_paired_document_matching(
    *,
    embedding_parquet: ParquetOrTable,
    matching_depths: Sequence[int] = DEFAULT_MATCHING_DEPTHS,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Paired document matching: each row's partner is the other half of the same doc.

    ``embedding_parquet`` must have ``original_document_id``, ``document_id``,
    and ``embedding`` and may be a :class:`pyarrow.Table`, :class:`pathlib.Path`,
    or URI string. Returns a DataFrame with ``matching_depth``,
    ``matched_doc_counts``, and ``error_rate``. The default for
    ``matching_depths`` is ``(1, 10, 100, 1000, 10000)``.
    """
    validate_paired_document_matching_embedding_schema(embedding_parquet)
    table, p = resolve_table(
        embedding_parquet,
        columns=["original_document_id", "document_id", "embedding"],
    )
    original_document_id_column = table.column("original_document_id")
    if original_document_id_column.null_count > 0:
        raise ValueError(f"{p} original_document_id column cannot contain null values.")
    original_document_ids = [
        str(value) for value in original_document_id_column.to_pylist()
    ]

    document_id_column = table.column("document_id")
    if document_id_column.null_count > 0:
        raise ValueError(f"{p} document_id column cannot contain null values.")
    document_ids = [str(value) for value in document_id_column.to_pylist()]
    emb = pa_vector_column_to_np_matrix(table.column("embedding")).copy()
    if len(document_ids) != emb.shape[0]:
        raise ValueError(
            f"{p} has {emb.shape[0]} embeddings but {len(document_ids)} document IDs."
        )
    n_zero = normalize_inplace(emb)
    if n_zero > 0:
        logger.warning(
            f"Found {n_zero} zero-norm vectors; replaced with uniform unit vector."
        )
    del table

    n = emb.shape[0]
    max_depth = n - 1
    depths_array = np.asarray(sorted(d for d in matching_depths if 1 <= d <= max_depth))
    if depths_array.size == 0:
        raise ValueError(f"No valid matching depths for n={n:,}; max_depth={max_depth}")
    matching_fractions = np.asarray([d / (n - 1) for d in depths_array])

    matched_indices = symmetrical_dense_matching(
        emb, int(max(depths_array)), show_progress=show_progress
    )
    correct_indices = get_partner_indices(original_document_ids, document_ids)

    hits = check_contains_correct_indices(
        matched_indices, correct_indices, depths_array.tolist()
    )
    hit_rate = hits.mean(axis=0)

    return pd.DataFrame(
        {
            "matching_depth": matching_fractions,
            "matched_doc_counts": depths_array,
            "error_rate": 1 - hit_rate,
        }
    )
