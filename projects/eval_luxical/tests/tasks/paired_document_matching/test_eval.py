"""Tests for paired_document_matching.eval."""

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from embeval._parquet_utils import pa_vector_column_to_np_matrix
from embeval.tasks.paired_document_matching.eval import (
    check_contains_correct_indices,
    evaluate_paired_document_matching,
    get_partner_indices,
)


def test_pa_vector_column_to_np_matrix() -> None:
    arr = pa.FixedSizeListArray.from_arrays(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32),
        list_size=3,
    )
    table = pa.table({"id": ["a", "b"], "embedding": arr})
    col = table.column("embedding")
    mat = pa_vector_column_to_np_matrix(col)
    assert mat.shape == (2, 3)
    assert mat.dtype == np.float32
    np.testing.assert_array_almost_equal(mat[0], [1.0, 2.0, 3.0])
    np.testing.assert_array_almost_equal(mat[1], [4.0, 5.0, 6.0])


def test_check_contains_correct_indices() -> None:
    indices = np.array([[1, 0, 2], [0, 2, 1], [2, 1, 0]], dtype=np.int64)
    correct_indices = np.array([1, 0, 2], dtype=np.int64)
    depths = [1, 2, 3]
    result = check_contains_correct_indices(indices, correct_indices, depths)
    assert result.shape == (3, 3)
    assert result[0, 0]
    assert result[0, 1]
    assert result[0, 2]
    assert result[1, 0]
    assert result[1, 1]
    assert result[1, 2]
    assert result[2, 0]
    assert result[2, 1]
    assert result[2, 2]


def test_get_partner_indices_uses_original_document_ids() -> None:
    partner_indices = get_partner_indices(
        original_document_ids=["doc_2", "doc_1", "doc_1", "doc_2"],
        document_ids=["doc_2_a", "doc_1_a", "doc_1_b", "doc_2_b"],
    )
    np.testing.assert_array_equal(partner_indices, np.array([3, 2, 1, 0]))


def test_run_paired_document_matching_eval_synthetic() -> None:
    base_vectors = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    emb = np.asarray(
        [
            base_vectors[2],
            base_vectors[0],
            base_vectors[1],
            base_vectors[1] * 0.99 + 0.01,
            base_vectors[0] * 0.99 + 0.01,
            base_vectors[2] * 0.99 + 0.01,
        ],
        dtype=np.float32,
    )
    dim = emb.shape[1]
    emb_pa = pa.FixedSizeListArray.from_arrays(emb.ravel(), list_size=dim)
    table = pa.table(
        {
            "original_document_id": [
                "doc_3",
                "doc_1",
                "doc_2",
                "doc_2",
                "doc_1",
                "doc_3",
            ],
            "document_id": [
                "doc_3_a",
                "doc_1_a",
                "doc_2_a",
                "doc_2_b",
                "doc_1_b",
                "doc_3_b",
            ],
            "embedding": emb_pa,
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "emb.parquet"
        pq.write_table(table, path)
        df = evaluate_paired_document_matching(
            embedding_parquet=path,
            matching_depths=[1, 2],
            show_progress=False,
        )
    assert df["matched_doc_counts"].tolist() == [1, 2]
    assert df["error_rate"].tolist() == [0.0, 0.0]


def test_run_paired_document_matching_eval_rejects_null_document_ids() -> None:
    emb = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    emb_pa = pa.FixedSizeListArray.from_arrays(emb.ravel(), list_size=4)
    table = pa.table(
        {
            "original_document_id": ["doc_1", "doc_1"],
            "document_id": ["doc_1_a", None],
            "embedding": emb_pa,
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "emb.parquet"
        pq.write_table(table, path)
        with pytest.raises(ValueError, match="document_id column cannot contain null"):
            evaluate_paired_document_matching(
                embedding_parquet=path,
                matching_depths=[1],
                show_progress=False,
            )


def test_run_paired_document_matching_eval_rejects_non_string_id_schema() -> None:
    emb = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    emb_pa = pa.FixedSizeListArray.from_arrays(emb.ravel(), list_size=4)
    table = pa.table(
        {
            "original_document_id": [1, 1],
            "document_id": ["doc_1_a", "doc_1_b"],
            "embedding": emb_pa,
        }
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "emb.parquet"
        pq.write_table(table, path)
        with pytest.raises(ValueError, match="must use a string type"):
            evaluate_paired_document_matching(
                embedding_parquet=path,
                matching_depths=[1],
                show_progress=False,
            )


def test_paired_document_matching_maps_zero_norm_vectors_to_uniform() -> None:
    emb = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    emb_pa = pa.FixedSizeListArray.from_arrays(emb.ravel(), list_size=4)
    table = pa.table(
        {
            "original_document_id": ["doc_1", "doc_1", "doc_2", "doc_2"],
            "document_id": ["doc_1_a", "doc_1_b", "doc_2_a", "doc_2_b"],
            "embedding": emb_pa,
        }
    )
    df = evaluate_paired_document_matching(
        embedding_parquet=table,
        matching_depths=[1, 2],
        show_progress=False,
    )
    assert df["matched_doc_counts"].tolist() == [1, 2]
    # Zero-norm doc_2_a maps to uniform [0.5, 0.5, 0.5, 0.5], matching doc_2_b at rank 1.
    assert df["error_rate"].tolist() == [0.0, 0.0]
