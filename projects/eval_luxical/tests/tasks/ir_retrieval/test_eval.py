"""Tests for ir_retrieval.eval."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from embeval.tasks.ir_retrieval.eval import (
    asymmetric_dense_retrieval,
    evaluate_ir_retrieval,
)


def test_asymmetric_dense_retrieval_basic() -> None:
    dim = 8
    n_queries = 5
    n_corpus = 20
    query_emb = np.random.randn(n_queries, dim).astype(np.float32)
    corpus_emb = np.random.randn(n_corpus, dim).astype(np.float32)
    query_emb /= np.linalg.norm(query_emb, axis=1, keepdims=True)
    corpus_emb /= np.linalg.norm(corpus_emb, axis=1, keepdims=True)

    indices, scores = asymmetric_dense_retrieval(
        query_emb, corpus_emb, top_k=10, show_progress=False
    )
    assert indices.shape == (n_queries, 10)
    assert scores.shape == (n_queries, 10)
    # Scores should be descending per query.
    for i in range(n_queries):
        assert np.all(scores[i, :-1] >= scores[i, 1:])


def test_asymmetric_dense_retrieval_finds_identical() -> None:
    """When a query is identical to a corpus doc, it should be top-1."""
    dim = 8
    corpus_emb = np.random.randn(10, dim).astype(np.float32)
    corpus_emb /= np.linalg.norm(corpus_emb, axis=1, keepdims=True)
    # Queries are copies of first 3 corpus docs.
    query_emb = corpus_emb[:3].copy()

    indices, scores = asymmetric_dense_retrieval(
        query_emb, corpus_emb, top_k=5, show_progress=False
    )
    # Each query's top result should be the matching corpus doc.
    assert indices[0, 0] == 0
    assert indices[1, 0] == 1
    assert indices[2, 0] == 2


def test_run_ir_retrieval_eval_synthetic() -> None:
    """End-to-end test with synthetic data where queries match corpus docs exactly."""
    dim = 16
    n_corpus = 50
    n_queries = 10

    rng = np.random.RandomState(42)
    corpus_emb = rng.randn(n_corpus, dim).astype(np.float32)
    corpus_emb /= np.linalg.norm(corpus_emb, axis=1, keepdims=True)

    # Queries are copies of corpus docs 0-9 with small noise.
    query_emb = (
        corpus_emb[:n_queries].copy()
        + rng.randn(n_queries, dim).astype(np.float32) * 0.01
    )
    query_emb /= np.linalg.norm(query_emb, axis=1, keepdims=True)

    corpus_ids = [f"c_{i}" for i in range(n_corpus)]
    query_ids = [f"q_{i}" for i in range(n_queries)]

    # qrels: each query i is relevant to corpus doc i.
    qrels_data = {
        "query_id": [f"q_{i}" for i in range(n_queries)],
        "corpus_id": [f"c_{i}" for i in range(n_queries)],
        "score": [1] * n_queries,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # Write query embeddings parquet.
        q_emb_pa = pa.FixedSizeListArray.from_arrays(query_emb.ravel(), list_size=dim)
        pq.write_table(
            pa.table({"id": query_ids, "embedding": q_emb_pa}),
            tmp_path / "queries.parquet",
        )

        # Write corpus embeddings parquet.
        c_emb_pa = pa.FixedSizeListArray.from_arrays(corpus_emb.ravel(), list_size=dim)
        pq.write_table(
            pa.table({"id": corpus_ids, "embedding": c_emb_pa}),
            tmp_path / "corpus.parquet",
        )

        # Write qrels parquet.
        pd.DataFrame(qrels_data).to_parquet(tmp_path / "qrels.parquet", index=False)

        df = evaluate_ir_retrieval(
            query_embeddings=tmp_path / "queries.parquet",
            corpus_embeddings=tmp_path / "corpus.parquet",
            qrels=tmp_path / "qrels.parquet",
            k_values=(1, 5, 10),
            show_progress=False,
        )

    assert "metric" in df.columns
    assert "k" in df.columns
    assert "value" in df.columns

    # With near-exact matches + small noise, NDCG@10 should be very high.
    ndcg_10 = float(df.loc[(df["metric"] == "ndcg") & (df["k"] == 10), "value"].iloc[0])
    assert ndcg_10 > 0.9, f"Expected NDCG@10 > 0.9, got {ndcg_10}"

    # Precision@1 should also be near-perfect.
    p_1 = float(df.loc[(df["metric"] == "precision") & (df["k"] == 1), "value"].iloc[0])
    assert p_1 > 0.9, f"Expected P@1 > 0.9, got {p_1}"


def test_run_ir_retrieval_eval_raises_on_missing_query_embeddings() -> None:
    dim = 4
    query_emb = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    corpus_emb = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        q_emb_pa = pa.FixedSizeListArray.from_arrays(query_emb.ravel(), list_size=dim)
        c_emb_pa = pa.FixedSizeListArray.from_arrays(corpus_emb.ravel(), list_size=dim)
        pq.write_table(
            pa.table({"id": ["q_1"], "embedding": q_emb_pa}),
            tmp_path / "queries.parquet",
        )
        pq.write_table(
            pa.table({"id": ["c_1"], "embedding": c_emb_pa}),
            tmp_path / "corpus.parquet",
        )
        pd.DataFrame(
            {
                "query_id": ["q_1", "q_2"],
                "corpus_id": ["c_1", "c_1"],
                "score": [1, 1],
            }
        ).to_parquet(tmp_path / "qrels.parquet", index=False)

        with pytest.raises(ValueError, match="missing query embeddings"):
            evaluate_ir_retrieval(
                query_embeddings=tmp_path / "queries.parquet",
                corpus_embeddings=tmp_path / "corpus.parquet",
                qrels=tmp_path / "qrels.parquet",
                show_progress=False,
            )


def test_run_ir_retrieval_eval_raises_on_mismatched_embedding_dims() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        q_emb_pa = pa.FixedSizeListArray.from_arrays(
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            list_size=4,
        )
        c_emb_pa = pa.FixedSizeListArray.from_arrays(
            np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
            list_size=3,
        )
        pq.write_table(
            pa.table({"id": ["q_1"], "embedding": q_emb_pa}),
            tmp_path / "queries.parquet",
        )
        pq.write_table(
            pa.table({"id": ["c_1"], "embedding": c_emb_pa}),
            tmp_path / "corpus.parquet",
        )
        pd.DataFrame(
            {
                "query_id": ["q_1"],
                "corpus_id": ["c_1"],
                "score": [1],
            }
        ).to_parquet(tmp_path / "qrels.parquet", index=False)

        with pytest.raises(ValueError, match="embedding dimensions must match"):
            evaluate_ir_retrieval(
                query_embeddings=tmp_path / "queries.parquet",
                corpus_embeddings=tmp_path / "corpus.parquet",
                qrels=tmp_path / "qrels.parquet",
                show_progress=False,
            )


def test_run_ir_retrieval_eval_raises_on_duplicate_corpus_ids() -> None:
    dim = 4
    query_emb = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    corpus_emb = np.asarray(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        q_emb_pa = pa.FixedSizeListArray.from_arrays(query_emb.ravel(), list_size=dim)
        c_emb_pa = pa.FixedSizeListArray.from_arrays(corpus_emb.ravel(), list_size=dim)
        pq.write_table(
            pa.table({"id": ["q_1"], "embedding": q_emb_pa}),
            tmp_path / "queries.parquet",
        )
        pq.write_table(
            pa.table({"id": ["c_1", "c_1"], "embedding": c_emb_pa}),
            tmp_path / "corpus.parquet",
        )
        pd.DataFrame(
            {
                "query_id": ["q_1"],
                "corpus_id": ["c_1"],
                "score": [1],
            }
        ).to_parquet(tmp_path / "qrels.parquet", index=False)

        with pytest.raises(ValueError, match="must contain unique IDs"):
            evaluate_ir_retrieval(
                query_embeddings=tmp_path / "queries.parquet",
                corpus_embeddings=tmp_path / "corpus.parquet",
                qrels=tmp_path / "qrels.parquet",
                show_progress=False,
            )


def test_ir_retrieval_maps_zero_norm_vectors_to_uniform() -> None:
    dim = 4
    query_emb = np.asarray([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    corpus_emb = np.asarray(
        [
            [0.5, 0.5, 0.5, 0.5],
            [-0.5, -0.5, -0.5, -0.5],
        ],
        dtype=np.float32,
    )
    q_table = pa.table(
        {
            "id": ["q_1"],
            "embedding": pa.FixedSizeListArray.from_arrays(
                query_emb.ravel(), list_size=dim
            ),
        }
    )
    c_table = pa.table(
        {
            "id": ["c_pos", "c_neg"],
            "embedding": pa.FixedSizeListArray.from_arrays(
                corpus_emb.ravel(), list_size=dim
            ),
        }
    )
    qrels_table = pa.table(
        {
            "query_id": ["q_1"],
            "corpus_id": ["c_pos"],
            "score": [1],
        }
    )
    df = evaluate_ir_retrieval(
        query_embeddings=q_table,
        corpus_embeddings=c_table,
        qrels=qrels_table,
        k_values=(1,),
        show_progress=False,
    )
    # Zero-norm query maps to uniform [0.5, 0.5, 0.5, 0.5], ranking c_pos first.
    p_1 = float(df.loc[(df["metric"] == "precision") & (df["k"] == 1), "value"].iloc[0])
    assert p_1 == pytest.approx(1.0)
