"""Multilabel classification evaluation from pre-embedded parquet inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics import f1_score

from embeval._parquet_utils import (
    ParquetOrTable,
    pa_vector_column_to_np_matrix,
    resolve_schema,
    resolve_table,
    source_label,
    validate_embedding_column_schema,
    validate_string_list_column_schema,
)
from embeval.small_nn_modeling import (
    DEFAULT_SUPERVISED_TRAIN_CONFIG,
    EarlyStoppingResult,
    TrainConfig,
    TrainResult,
    TwoLayerReLUNet,
    TwoLayerReLUNetConfig,
    build_two_layer_relu,
    require_matching_embedding_dim,
    train as train_small_nn,
)

PRECISION_AT_K = 3
POSITIVE_PROBABILITY_THRESHOLD = 0.5
# One hundredth is fine enough that a rarer label can clear the cutoff, and coarse
# enough that two fits with the same ranking pick the same operating point.
_DECISION_THRESHOLD_GRID = tuple(round(step / 100, 2) for step in range(1, 100))


def load_embeddings_and_label_lists(
    embedding_parquet: ParquetOrTable,
    default_name: str = "<in-memory pa.Table>",
) -> tuple[NDArray[np.float32], list[list[str]]]:
    """Load embeddings and per-row string label lists.

    The parquet or table must have ``embedding`` and ``labels`` (a list of strings).
    """
    schema, p = resolve_schema(embedding_parquet, default_name=default_name)
    validate_embedding_column_schema(schema, p, "embedding")
    validate_string_list_column_schema(schema, p, "labels")
    table, _ = resolve_table(
        embedding_parquet, columns=["embedding", "labels"], default_name=default_name
    )
    X = pa_vector_column_to_np_matrix(table.column("embedding")).copy()
    label_column = table.column("labels")
    if label_column.null_count > 0:
        raise ValueError(f"{p} labels column cannot contain null values.")
    label_lists: list[list[str]] = label_column.to_pylist()
    if X.shape[0] != len(label_lists):
        raise ValueError(
            f"{p} has {X.shape[0]} embeddings but {len(label_lists)} label rows."
        )
    return X, label_lists


def binarize_probabilities(
    probabilities: NDArray[np.float32],
    threshold: float = POSITIVE_PROBABILITY_THRESHOLD,
) -> NDArray[np.int32]:
    return (probabilities >= threshold).astype(np.int32)


def choose_decision_threshold(
    y_true: NDArray[np.float32] | NDArray[np.int32],
    probabilities: NDArray[np.float32],
) -> float:
    """Cutoff that maximizes micro-F1 on this split.

    Call this on validation probabilities. The same cutoff then scores train
    and test, so the test labels never pick the operating point. Ties stay
    near 0.5: a lower cutoff can match micro-F1 while emitting extra labels.
    """
    truth = (np.asarray(y_true) > 0).ravel()
    scores = np.asarray(probabilities).ravel()
    # ``scores >= float_threshold`` casts Python float thresholds to ``scores.dtype``
    # in NumPy >= 2, so matching edge dtypes gives identical boundary comparisons.
    edges = np.asarray(_DECISION_THRESHOLD_GRID, dtype=scores.dtype)
    bins = np.searchsorted(edges, scores, side="right")
    n_bins = len(_DECISION_THRESHOLD_GRID) + 1
    pos_suffix = np.bincount(bins[truth], minlength=n_bins)[1:][::-1].cumsum()[::-1]
    all_suffix = np.bincount(bins, minlength=n_bins)[1:][::-1].cumsum()[::-1]
    denom = all_suffix + int(truth.sum())

    best_threshold = POSITIVE_PROBABILITY_THRESHOLD
    best_f1 = -1.0
    best_distance = abs(best_threshold - POSITIVE_PROBABILITY_THRESHOLD)
    for index, threshold in enumerate(_DECISION_THRESHOLD_GRID):
        d = int(denom[index])
        micro_f1 = 0.0 if d == 0 else float(2 * int(pos_suffix[index]) / d)
        distance = abs(threshold - POSITIVE_PROBABILITY_THRESHOLD)
        if micro_f1 > best_f1 or (
            micro_f1 == best_f1
            and (
                distance < best_distance
                or (distance == best_distance and threshold < best_threshold)
            )
        ):
            best_threshold = threshold
            best_f1 = micro_f1
            best_distance = distance
    return best_threshold


def precision_at_k(
    y_true: NDArray[np.float32] | NDArray[np.int32],
    y_score: NDArray[np.float32],
    k: int = PRECISION_AT_K,
) -> float:
    """Mean precision of the top-k scored labels.

    Each example contributes ``|top_k ∩ true| / k``. When fewer than ``k`` labels
    exist, the ranking uses every label and divides by that count.
    """
    if k < 1:
        raise ValueError("k must be a positive integer.")
    if y_true.ndim != 2 or y_true.shape != y_score.shape:
        raise ValueError("y_true and y_score must be 2D arrays of the same shape.")
    n_rows, n_labels = y_true.shape
    if n_rows == 0 or n_labels == 0:
        raise ValueError("precision_at_k requires at least one row and one label.")
    k_eff = min(k, int(n_labels))
    ranking = np.argsort(-y_score, axis=1, kind="mergesort")[:, :k_eff]
    hits = np.take_along_axis(np.asarray(y_true), ranking, axis=1).sum(axis=1)
    return float(np.mean(hits / k_eff))


def multilabel_f1_scores(
    y_true: NDArray[np.float32] | NDArray[np.int32],
    y_pred: NDArray[np.int32],
) -> tuple[float, float]:
    """Return micro-F1 and macro-F1 over every label column."""
    n_labels = int(y_true.shape[1])
    labels = list(range(n_labels))
    micro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            average="micro",
            labels=labels,
            zero_division=0.0,  # pyright: ignore[reportArgumentType]
        )
    )
    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=labels,
            zero_division=0.0,  # pyright: ignore[reportArgumentType]
        )
    )
    return micro_f1, macro_f1


def encode_label_lists(
    label_lists: list[list[str]],
    label_names: tuple[str, ...],
    source: str,
) -> NDArray[np.float32]:
    index = {name: class_index for class_index, name in enumerate(label_names)}
    encoded = np.zeros((len(label_lists), len(label_names)), dtype=np.float32)
    for row_index, labels in enumerate(label_lists):
        for label in labels:
            class_index = index.get(label)
            if class_index is None:
                raise ValueError(
                    f"{source} contains label {label!r} which is absent from the training set."
                )
            encoded[row_index, class_index] = 1.0
    return encoded


@dataclass(frozen=True, kw_only=True)
class MultilabelClassificationEvalResult:
    """Fitted multilabel model and its scores.

    Probabilities use the sorted training vocabulary in ``label_names``.
    Hard F1 labels use the cutoff that maximizes validation micro-F1.
    ``early_stopping`` is set only when ``TrainConfig.early_stopping_patience`` is.
    """

    micro_f1_train: float
    micro_f1_validation: float
    micro_f1_test: float
    macro_f1_train: float
    macro_f1_validation: float
    macro_f1_test: float
    precision_at_3_train: float
    precision_at_3_validation: float
    precision_at_3_test: float
    decision_threshold: float
    n_train: int
    n_validation: int
    n_test: int
    n_labels: int
    epochs_trained: int
    early_stopping: EarlyStoppingResult | None
    label_names: tuple[str, ...]
    model: TwoLayerReLUNet
    y_train: NDArray[np.float32]
    y_validation: NDArray[np.float32]
    y_test: NDArray[np.float32]
    y_train_pred: NDArray[np.float32]
    y_validation_pred: NDArray[np.float32]
    y_test_pred: NDArray[np.float32]

    def metrics_frame(self) -> pd.DataFrame:
        """One-row table of micro-F1, macro-F1, and precision@3."""
        stopping = self.early_stopping
        row: dict[str, float | int | None] = {
            "micro_f1_train": self.micro_f1_train,
            "micro_f1_validation": self.micro_f1_validation,
            "micro_f1_test": self.micro_f1_test,
            "macro_f1_train": self.macro_f1_train,
            "macro_f1_validation": self.macro_f1_validation,
            "macro_f1_test": self.macro_f1_test,
            "precision_at_3_train": self.precision_at_3_train,
            "precision_at_3_validation": self.precision_at_3_validation,
            "precision_at_3_test": self.precision_at_3_test,
            "decision_threshold": self.decision_threshold,
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "n_test": self.n_test,
            "n_labels": self.n_labels,
            "best_epoch": None if stopping is None else stopping.best_epoch,
            "epochs_trained": None if stopping is None else self.epochs_trained,
            "best_val_loss": None if stopping is None else stopping.best_val_loss,
        }
        return pd.DataFrame(
            [{key: value for key, value in row.items() if value is not None}]
        )


def _score_split(
    y_true: NDArray[np.float32],
    probabilities: NDArray[np.float32],
    threshold: float,
) -> tuple[float, float, float]:
    hard = binarize_probabilities(probabilities, threshold)
    micro_f1, macro_f1 = multilabel_f1_scores(y_true, hard)
    precision = precision_at_k(y_true, probabilities)
    return micro_f1, macro_f1, precision


def _batch_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, targets)


@torch.inference_mode()
def _mean_bce_with_logits_loss(
    model: torch.nn.Module,
    X: NDArray[np.float32],
    y: NDArray[np.float32] | NDArray[np.int64],
    batch_size: int,
) -> float:
    targets = np.asarray(y, dtype=np.float32)
    total_loss = 0.0
    n_rows = int(X.shape[0])
    n_labels = int(targets.shape[1])
    for start in range(0, n_rows, batch_size):
        logits = model(torch.from_numpy(X[start : start + batch_size]))
        batch_targets = torch.from_numpy(targets[start : start + batch_size])
        total_loss += F.binary_cross_entropy_with_logits(
            logits, batch_targets, reduction="sum"
        ).item()
    return total_loss / (n_rows * n_labels)


def train(
    config: TrainConfig,
    model: TwoLayerReLUNet,
    X: NDArray[np.float32],
    y: NDArray[np.float32],
    X_val: NDArray[np.float32],
    y_val: NDArray[np.float32],
) -> TrainResult:
    """Train ``model`` with multilabel binary cross-entropy."""
    return train_small_nn(
        config=config,
        model=model,
        X=X,
        y=y,
        batch_loss=_batch_bce_with_logits,
        X_val=X_val,
        y_val=y_val,
        validation_loss=_mean_bce_with_logits_loss,
    )


@torch.inference_mode()
def predict(
    model: TwoLayerReLUNet,
    X: NDArray[np.float32],
    batch_size: int = 8 * 1024,
) -> NDArray[np.float32]:
    """Return per-label probabilities."""
    n_labels = model.config.output_dim
    probabilities = np.empty((X.shape[0], n_labels), dtype=np.float32)
    for start in range(0, X.shape[0], batch_size):
        logits = model(torch.from_numpy(X[start : start + batch_size]))
        probabilities[start : start + batch_size] = torch.sigmoid(logits).numpy()
    return probabilities


def evaluate_multilabel_classification(
    *,
    train_embeddings: ParquetOrTable,
    validation_embeddings: ParquetOrTable,
    test_embeddings: ParquetOrTable,
    train_config: TrainConfig = DEFAULT_SUPERVISED_TRAIN_CONFIG,
    model_config: TwoLayerReLUNetConfig | None = None,
) -> MultilabelClassificationEvalResult:
    """Train a ReLU model with BCE and score micro-F1, macro-F1, and precision@3.

    Columns are ``embedding`` and ``labels`` (a list of strings). The
    label vocabulary is fit on the training split only. Early stopping stays
    off unless ``train_config.early_stopping_patience`` is set; then the lowest
    validation loss selects the checkpoint and training may stop early.
    """
    X_train, train_labels = load_embeddings_and_label_lists(
        train_embeddings, default_name="train_embeddings"
    )
    X_val, validation_labels = load_embeddings_and_label_lists(
        validation_embeddings, default_name="validation_embeddings"
    )
    X_test, test_labels = load_embeddings_and_label_lists(
        test_embeddings, default_name="test_embeddings"
    )
    input_dim = require_matching_embedding_dim(
        X_train, {"validation": X_val, "test": X_test}
    )

    # encode_label_lists is called once per split against the training vocabulary.
    label_names = tuple(sorted({label for row in train_labels for label in row}))
    if len(label_names) < 1:
        raise ValueError("Training labels must include at least one label.")
    y_train = encode_label_lists(
        train_labels, label_names, source_label(train_embeddings, "train_embeddings")
    )
    y_validation = encode_label_lists(
        validation_labels,
        label_names,
        source_label(validation_embeddings, "validation_embeddings"),
    )
    y_test = encode_label_lists(
        test_labels, label_names, source_label(test_embeddings, "test_embeddings")
    )
    model = build_two_layer_relu(
        model_config,
        input_dim=input_dim,
        output_dim=len(label_names),
        default_init_seed=train_config.seed,
    )
    train_result = train(
        config=train_config,
        model=model,
        X=X_train,
        y=y_train,
        X_val=X_val,
        y_val=y_validation,
    )
    y_train_pred = predict(model, X_train)
    y_validation_pred = predict(model, X_val)
    y_test_pred = predict(model, X_test)
    decision_threshold = choose_decision_threshold(y_validation, y_validation_pred)
    micro_f1_train, macro_f1_train, precision_train = _score_split(
        y_train, y_train_pred, decision_threshold
    )
    micro_f1_validation, macro_f1_validation, precision_validation = _score_split(
        y_validation, y_validation_pred, decision_threshold
    )
    micro_f1_test, macro_f1_test, precision_test = _score_split(
        y_test, y_test_pred, decision_threshold
    )
    return MultilabelClassificationEvalResult(
        micro_f1_train=micro_f1_train,
        micro_f1_validation=micro_f1_validation,
        micro_f1_test=micro_f1_test,
        macro_f1_train=macro_f1_train,
        macro_f1_validation=macro_f1_validation,
        macro_f1_test=macro_f1_test,
        precision_at_3_train=precision_train,
        precision_at_3_validation=precision_validation,
        precision_at_3_test=precision_test,
        decision_threshold=decision_threshold,
        n_train=int(X_train.shape[0]),
        n_validation=int(X_val.shape[0]),
        n_test=int(X_test.shape[0]),
        n_labels=len(label_names),
        epochs_trained=train_result.epochs_trained,
        early_stopping=train_result.early_stopping,
        label_names=label_names,
        model=model,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
        y_train_pred=y_train_pred,
        y_validation_pred=y_validation_pred,
        y_test_pred=y_test_pred,
    )
