"""Smoke and in-memory PyArrow table tests for the top-level :mod:`embeval` surface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import embeval
from embeval import (
    TrainConfig,
    evaluate_binary_classification,
    evaluate_ir_retrieval,
    evaluate_multiclass_classification,
    evaluate_multilabel_classification,
    evaluate_paired_document_matching,
    slice_thermal_band_tables,
)
from embeval._parquet_utils import _pa_vector_col


def test_embeval_all_exports() -> None:
    for name in embeval.__all__:
        assert getattr(embeval, name) is not None


def test_in_memory_tables_and_thermal_band_slicing(tmp_path: Path) -> None:
    emb = np.random.default_rng(7).standard_normal((8, 6)).astype(np.float32)
    vec = _pa_vector_col(emb)

    split_tbl = pa.table(
        {
            "original_document_id": [f"d{i // 2}" for i in range(8)],
            "document_id": [f"h{i}" for i in range(8)],
            "embedding": vec,
        }
    )
    pq.write_table(split_tbl, tmp_path / "split.parquet")
    pd.testing.assert_frame_equal(
        evaluate_paired_document_matching(
            embedding_parquet=split_tbl, matching_depths=(1, 3)
        ),
        evaluate_paired_document_matching(
            embedding_parquet=tmp_path / "split.parquet", matching_depths=(1, 3)
        ),
    )
    bands = slice_thermal_band_tables(split_tbl, temperatures=(0.02, 0.2))
    assert (
        list(bands) == ["band_0", "band_1", "combined"]
        and bands["band_0"].column("embedding").type.list_size == 3
    )

    q_tbl = pa.table(
        {"id": [f"q{i}" for i in range(2)], "embedding": _pa_vector_col(emb[:2])}
    )
    c_tbl = pa.table({"id": [f"c{i}" for i in range(8)], "embedding": vec})
    qrels = pa.table(
        {
            "query_id": ["q0", "q1"],
            "corpus_id": ["c0", "c1"],
            "score": pa.array([1, 1], type=pa.int64()),
        }
    )
    assert (
        len(
            evaluate_ir_retrieval(
                query_embeddings=q_tbl,
                corpus_embeddings=c_tbl,
                qrels=qrels,
                k_values=(1, 3),
            )
        )
        == 8
    )

    cfg = TrainConfig(num_epochs=1, optimizer_lr=1e-2, batch_size=2, seed=0)
    bin_t = pa.table({"embedding": vec, "label": [float(i % 2) for i in range(8)]})
    mc_t = pa.table({"embedding": vec, "label": [["a", "b"][i % 2] for i in range(8)]})
    ml_t = pa.table(
        {
            "embedding": vec,
            "labels": [["x", "y"] if i % 2 == 0 else ["z"] for i in range(8)],
        }
    )
    assert (
        evaluate_binary_classification(
            train_embeddings=bin_t, test_embeddings=bin_t, train_config=cfg
        ).n_test
        == 8
    )
    assert (
        evaluate_multiclass_classification(
            train_embeddings=mc_t,
            validation_embeddings=mc_t,
            test_embeddings=mc_t,
            train_config=cfg,
        ).n_test
        == 8
    )
    assert (
        evaluate_multilabel_classification(
            train_embeddings=ml_t,
            validation_embeddings=ml_t,
            test_embeddings=ml_t,
            train_config=cfg,
        ).n_test
        == 8
    )
