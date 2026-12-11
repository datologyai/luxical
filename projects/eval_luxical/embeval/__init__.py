"""Embedding model evaluation on explicit parquet files.

**Quick start**::

    from embeval import (
        TrainConfig,
        evaluate_binary_classification,
        evaluate_multiclass_classification,
        evaluate_multilabel_classification,
        evaluate_paired_document_matching,
        evaluate_paired_document_matching_lexical,
        evaluate_ir_retrieval,
    )

    result = evaluate_binary_classification(
        train_embeddings="train_emb.parquet",
        test_embeddings="test_emb.parquet",
    )
    result.model  # fitted classifier
    result.metrics_frame()  # train and test Gini
    # Optional: custom training hyperparameters
    result = evaluate_binary_classification(
        train_embeddings="train.parquet",
        test_embeddings="test.parquet",
        train_config=TrainConfig(num_epochs=5, optimizer_lr=3e-3, batch_size=2048),
    )

    # Optional: train the Luxical projector and the ReLU head together on text.
    finetuned = finetune_binary_classification(
        embedder=embedder,
        train_texts=train_texts,
        train_labels=train_labels,
        test_texts=test_texts,
        test_labels=test_labels,
    )
    finetuned.model
    finetuned.embedder
    finetuned.metrics_frame()

    df = evaluate_paired_document_matching(embedding_parquet="split_emb.parquet")

    df = evaluate_ir_retrieval(
        query_embeddings="queries.parquet",
        corpus_embeddings="corpus.parquet",
        qrels="qrels.parquet",
    )

**Persisting results** — classification returns a result object; call
``result.metrics_frame()`` for the metrics table. Paired document matching and
IR retrieval evaluators return a :class:`pandas.DataFrame`. Save either frame
with ``to_csv``.

**Data prep** — :func:`create_paired_document_dataset` builds paired document
text parquets from a source ``id``, ``text`` file.

The functions above are the supported library surface. They are defined on the
task modules under ``embeval.tasks``.
"""

from __future__ import annotations

from embeval._parquet_utils import ParquetOrTable, slice_thermal_band_tables
from embeval.tasks.binary_classification.eval import (
    BinaryClassificationEvalResult,
    evaluate_binary_classification,
)
from embeval.tasks.ir_retrieval.eval import evaluate_ir_retrieval
from embeval.tasks.multiclass_classification.eval import (
    MulticlassClassificationEvalResult,
    evaluate_multiclass_classification,
)
from embeval.tasks.multilabel_classification.eval import (
    MultilabelClassificationEvalResult,
    evaluate_multilabel_classification,
)
from embeval.finetune import (
    FinetuneConfig,
    default_finetune_config,
    finetune_binary_classification,
    finetune_multiclass_classification,
    finetune_multilabel_classification,
    save_finetuned_checkpoint,
)
from embeval.small_nn_modeling import TrainConfig, TwoLayerReLUNetConfig
from embeval.tasks.paired_document_matching.eval import (
    evaluate_paired_document_matching,
)
from embeval.tasks.paired_document_matching.lexical_baseline import (
    evaluate_paired_document_matching_lexical,
)
from embeval.tasks.paired_document_matching.split_data import (
    create_paired_document_dataset,
)

__all__ = [
    "BinaryClassificationEvalResult",
    "FinetuneConfig",
    "MulticlassClassificationEvalResult",
    "MultilabelClassificationEvalResult",
    "ParquetOrTable",
    "TrainConfig",
    "TwoLayerReLUNetConfig",
    "create_paired_document_dataset",
    "default_finetune_config",
    "evaluate_binary_classification",
    "evaluate_ir_retrieval",
    "evaluate_multiclass_classification",
    "evaluate_multilabel_classification",
    "evaluate_paired_document_matching",
    "evaluate_paired_document_matching_lexical",
    "finetune_binary_classification",
    "finetune_multiclass_classification",
    "finetune_multilabel_classification",
    "save_finetuned_checkpoint",
    "slice_thermal_band_tables",
]
