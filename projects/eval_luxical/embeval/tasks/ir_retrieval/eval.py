"""IR retrieval evaluation: queries vs corpus with qrels, using standard IR metrics."""

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytrec_eval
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
    validate_integer_column_schema,
    validate_string_column_schema,
)

logger = logging.getLogger(__name__)

DEFAULT_K_VALUES = (1, 3, 5, 10, 100)


def validate_ir_embedding_schema(
    embedding_parquet: ParquetOrTable,
    default_name: str = "<in-memory pa.Table>",
) -> None:
    schema, label = resolve_schema(embedding_parquet, default_name=default_name)
    validate_string_column_schema(schema, label, "id")
    validate_embedding_column_schema(schema, label, "embedding")


def asymmetric_dense_retrieval(
    query_emb: NDArray[np.float32],
    corpus_emb: NDArray[np.float32],
    top_k: int,
    batch_size: int = 512,
    show_progress: bool = True,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Dense retrieval of top-K corpus docs for each query.

    Returns (indices, scores) each of shape (n_queries, top_k).
    """
    n_queries = query_emb.shape[0]
    top_k = min(top_k, corpus_emb.shape[0])
    all_indices = np.zeros((n_queries, top_k), dtype=np.int64)
    all_scores = np.zeros((n_queries, top_k), dtype=np.float32)

    corpus_t = torch.from_numpy(corpus_emb)

    with tqdm(
        total=n_queries,
        desc="IR retrieval",
        unit="query",
        disable=not show_progress,
    ) as pbar:
        for start in range(0, n_queries, batch_size):
            end = min(start + batch_size, n_queries)
            q_batch = torch.from_numpy(query_emb[start:end])
            scores = q_batch @ corpus_t.T
            topk = torch.topk(scores, top_k, dim=1)
            all_indices[start:end] = topk.indices.numpy()
            all_scores[start:end] = topk.values.numpy()
            pbar.update(end - start)

    return all_indices, all_scores


def evaluate_ir_retrieval(
    *,
    query_embeddings: ParquetOrTable,
    corpus_embeddings: ParquetOrTable,
    qrels: ParquetOrTable,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    retrieval_batch_size: int = 512,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Dense retrieval metrics over query, corpus, and qrels parquets or PyArrow tables.

    ``query_embeddings`` and ``corpus_embeddings`` must have ``id`` and
    ``embedding``. ``qrels`` has ``query_id``, ``corpus_id``, and ``score``.
    Inputs may be :class:`pyarrow.Table`, :class:`pathlib.Path`, or URI strings
    such as ``s3://``. Returns a DataFrame with columns ``metric``, ``k``, and
    ``value`` for NDCG, MAP, recall, and precision at each k.
    """
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values must be a non-empty sequence of positive integers.")

    # Load embeddings.
    validate_ir_embedding_schema(query_embeddings, default_name="query_embeddings")
    q_table, p_query = resolve_table(
        query_embeddings, columns=["id", "embedding"], default_name="query_embeddings"
    )
    query_id_column = q_table.column("id")
    if query_id_column.null_count > 0:
        raise ValueError(f"{p_query} id column cannot contain null values.")
    query_ids = [str(value) for value in query_id_column.to_pylist()]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError(f"{p_query} id column must contain unique IDs.")
    query_emb = pa_vector_column_to_np_matrix(q_table.column("embedding")).copy()
    del q_table

    validate_ir_embedding_schema(corpus_embeddings, default_name="corpus_embeddings")
    c_table, p_corpus = resolve_table(
        corpus_embeddings,
        columns=["id", "embedding"],
        default_name="corpus_embeddings",
    )
    corpus_id_column = c_table.column("id")
    if corpus_id_column.null_count > 0:
        raise ValueError(f"{p_corpus} id column cannot contain null values.")
    corpus_ids = [str(value) for value in corpus_id_column.to_pylist()]
    if len(set(corpus_ids)) != len(corpus_ids):
        raise ValueError(f"{p_corpus} id column must contain unique IDs.")
    corpus_emb = pa_vector_column_to_np_matrix(c_table.column("embedding")).copy()
    del c_table
    if query_emb.shape[1] != corpus_emb.shape[1]:
        raise ValueError(
            "Query and corpus embedding dimensions must match, but got "
            f"{query_emb.shape[1]} and {corpus_emb.shape[1]}."
        )

    # Normalize embeddings (map zero-norm vectors to the uniform unit vector).
    for emb in (query_emb, corpus_emb):
        n_zero = normalize_inplace(emb)
        if n_zero > 0:
            logger.warning(
                f"Found {n_zero} zero-norm vectors; replaced with uniform unit vector."
            )

    # Load qrels.
    schema, p_qrels = resolve_schema(qrels, default_name="qrels")
    validate_string_column_schema(schema, p_qrels, "query_id")
    validate_string_column_schema(schema, p_qrels, "corpus_id")
    validate_integer_column_schema(schema, p_qrels, "score")

    qrels_table, _ = resolve_table(
        qrels, columns=["query_id", "corpus_id", "score"], default_name="qrels"
    )
    df_qrels = qrels_table.to_pandas()
    qrel_cols = ("query_id", "corpus_id", "score")
    if df_qrels[list(qrel_cols)].isnull().to_numpy().any():
        raise ValueError(f"{p_qrels} qrels columns cannot contain null values.")
    if df_qrels.duplicated(subset=["query_id", "corpus_id"]).any():
        raise ValueError(f"{p_qrels} contains duplicate (query_id, corpus_id) rows.")

    scores = pd.to_numeric(df_qrels["score"], errors="raise")
    score_array = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(score_array).all():
        raise ValueError(f"{p_qrels} qrels score column must be finite.")

    qrels_by_query: dict[str, dict[str, int]] = {}
    for query_id, corpus_id, score in zip(
        df_qrels["query_id"],
        df_qrels["corpus_id"],
        score_array,
        strict=True,
    ):
        qrels_by_query.setdefault(str(query_id), {})[str(corpus_id)] = int(score)

    query_id_set = {str(qid) for qid in query_ids}
    corpus_id_set = {str(cid) for cid in corpus_ids}
    qrels_query_ids = set(qrels_by_query)
    qrels_corpus_ids = {
        cid for query_qrels in qrels_by_query.values() for cid in query_qrels
    }

    missing_query_ids = sorted(qrels_query_ids - query_id_set)
    missing_corpus_ids = sorted(qrels_corpus_ids - corpus_id_set)
    if missing_query_ids or missing_corpus_ids:
        message_parts: list[str] = []
        if missing_query_ids:
            message_parts.append(
                f"missing query embeddings for {len(missing_query_ids)} qrels queries"
            )
        if missing_corpus_ids:
            message_parts.append(
                "missing corpus embeddings for "
                f"{len(missing_corpus_ids)} qrels documents"
            )
        raise ValueError(
            "Cannot run IR retrieval with incomplete embeddings: "
            + "; ".join(message_parts)
        )

    logger.info(
        f"Loaded {len(query_emb):,} queries, {len(corpus_emb):,} corpus docs, "
        f"{len(qrels_by_query):,} qrels entries"
    )

    # Dense retrieval.
    max_k = max(k_values)
    indices, scores = asymmetric_dense_retrieval(
        query_emb,
        corpus_emb,
        top_k=max_k,
        batch_size=retrieval_batch_size,
        show_progress=show_progress,
    )

    # Build run dict: {query_id: {corpus_id: score}}.
    corpus_id_list = [str(cid) for cid in corpus_ids]
    run: dict[str, dict[str, float]] = {}
    for i, qid in enumerate(query_ids):
        qid_str = str(qid)
        if qid_str not in qrels_by_query:
            continue
        run[qid_str] = {
            corpus_id_list[int(indices[i, j])]: float(scores[i, j])
            for j in range(indices.shape[1])
        }

    # Compute metrics with pytrec_eval.
    metric_strings = set()
    for k in k_values:
        metric_strings.add(f"ndcg_cut_{k}")
        metric_strings.add(f"map_cut_{k}")
        metric_strings.add(f"recall_{k}")
        metric_strings.add(f"P_{k}")

    evaluator = pytrec_eval.RelevanceEvaluator(qrels_by_query, metric_strings)
    results = evaluator.evaluate(run)

    # Aggregate per-query results into means.
    rows = []
    for k in k_values:
        for metric_name, pytrec_key in [
            ("ndcg", f"ndcg_cut_{k}"),
            ("map", f"map_cut_{k}"),
            ("recall", f"recall_{k}"),
            ("precision", f"P_{k}"),
        ]:
            values = [r[pytrec_key] for r in results.values() if pytrec_key in r]
            if values:
                rows.append({"metric": metric_name, "k": k, "value": np.mean(values)})

    return pd.DataFrame(rows)
