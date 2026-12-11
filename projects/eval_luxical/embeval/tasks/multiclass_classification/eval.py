"""Multiclass classification evaluation from pre-embedded parquet inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, f1_score

from embeval._parquet_utils import (
    ParquetOrTable,
    pa_vector_column_to_np_matrix,
    resolve_schema,
    resolve_table,
    source_label,
    validate_embedding_column_schema,
    validate_string_column_schema,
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

MIN_CLASSES = 2


def load_embeddings_and_labels(
    embedding_parquet: ParquetOrTable,
    default_name: str = "<in-memory pa.Table>",
) -> tuple[NDArray[np.float32], list[str]]:
    """Load embeddings and string class labels.

    The parquet or table must have an ``embedding`` column and a string ``label`` column.
    """
    schema, p = resolve_schema(embedding_parquet, default_name=default_name)
    validate_embedding_column_schema(schema, p, "embedding")
    validate_string_column_schema(schema, p, "label")
    table, _ = resolve_table(
        embedding_parquet, columns=["embedding", "label"], default_name=default_name
    )
    X = pa_vector_column_to_np_matrix(table.column("embedding")).copy()
    label_column = table.column("label")
    if label_column.null_count > 0:
        raise ValueError(f"{p} label column cannot contain null values.")
    labels: list[str] = []
    for row_index, value in enumerate(label_column.to_pylist()):
        if not isinstance(value, str) or value == "":
            raise ValueError(
                f"{p} label column must contain non-empty strings (row {row_index})."
            )
        labels.append(value)
    if X.shape[0] != len(labels):
        raise ValueError(f"{p} has {X.shape[0]} embeddings but {len(labels)} labels.")
    return X, labels


def encode_labels(
    labels: list[str],
    label_names: tuple[str, ...],
    source: str,
) -> NDArray[np.int64]:
    index = {name: class_index for class_index, name in enumerate(label_names)}
    encoded = np.empty(len(labels), dtype=np.int64)
    for row_index, label in enumerate(labels):
        class_index = index.get(label)
        if class_index is None:
            raise ValueError(
                f"{source} contains label {label!r} which is absent from the training set."
            )
        encoded[row_index] = class_index
    return encoded


def multiclass_scores(
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
    n_classes: int,
) -> tuple[float, float]:
    """Return macro-F1 and accuracy over the training class set."""
    labels = list(range(n_classes))
    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=labels,
            zero_division=0.0,  # pyright: ignore[reportArgumentType]
        )
    )
    accuracy = float(accuracy_score(y_true, y_pred))
    return macro_f1, accuracy


@dataclass(frozen=True, kw_only=True)
class MulticlassClassificationEvalResult:
    """Fitted multiclass model and its scores.

    Class indices follow ``label_names``, the sorted training vocabulary.
    ``early_stopping`` is set only when ``TrainConfig.early_stopping_patience`` is.
    """

    macro_f1_train: float
    macro_f1_validation: float
    macro_f1_test: float
    accuracy_train: float
    accuracy_validation: float
    accuracy_test: float
    n_train: int
    n_validation: int
    n_test: int
    n_classes: int
    epochs_trained: int
    early_stopping: EarlyStoppingResult | None
    label_names: tuple[str, ...]
    model: TwoLayerReLUNet
    y_train: NDArray[np.int64]
    y_validation: NDArray[np.int64]
    y_test: NDArray[np.int64]
    y_train_pred: NDArray[np.int64]
    y_validation_pred: NDArray[np.int64]
    y_test_pred: NDArray[np.int64]

    def metrics_frame(self) -> pd.DataFrame:
        """One-row table of macro-F1 and accuracy."""
        stopping = self.early_stopping
        row: dict[str, float | int | None] = {
            "macro_f1_train": self.macro_f1_train,
            "macro_f1_validation": self.macro_f1_validation,
            "macro_f1_test": self.macro_f1_test,
            "accuracy_train": self.accuracy_train,
            "accuracy_validation": self.accuracy_validation,
            "accuracy_test": self.accuracy_test,
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "n_test": self.n_test,
            "n_classes": self.n_classes,
            "best_epoch": None if stopping is None else stopping.best_epoch,
            "epochs_trained": None if stopping is None else self.epochs_trained,
            "best_val_loss": None if stopping is None else stopping.best_val_loss,
        }
        return pd.DataFrame(
            [{key: value for key, value in row.items() if value is not None}]
        )


def _batch_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, targets)


@torch.inference_mode()
def _mean_cross_entropy_loss(
    model: torch.nn.Module,
    X: NDArray[np.float32],
    y: NDArray[np.float32] | NDArray[np.int64],
    batch_size: int,
) -> float:
    labels = np.asarray(y)
    total_loss = 0.0
    n_rows = int(X.shape[0])
    for start in range(0, n_rows, batch_size):
        logits = model(torch.from_numpy(X[start : start + batch_size]))
        targets = torch.from_numpy(labels[start : start + batch_size])
        total_loss += F.cross_entropy(logits, targets, reduction="sum").item()
    return total_loss / n_rows


def train(
    config: TrainConfig,
    model: TwoLayerReLUNet,
    X: NDArray[np.float32],
    y: NDArray[np.int64],
    X_val: NDArray[np.float32],
    y_val: NDArray[np.int64],
) -> TrainResult:
    """Train ``model`` with cross-entropy."""
    return train_small_nn(
        config=config,
        model=model,
        X=X,
        y=y,
        batch_loss=_batch_cross_entropy,
        X_val=X_val,
        y_val=y_val,
        validation_loss=_mean_cross_entropy_loss,
    )


@torch.inference_mode()
def predict(
    model: TwoLayerReLUNet,
    X: NDArray[np.float32],
    batch_size: int = 8 * 1024,
) -> NDArray[np.int64]:
    """Return predicted class indices."""
    predictions = np.empty(X.shape[0], dtype=np.int64)
    for start in range(0, X.shape[0], batch_size):
        logits = model(torch.from_numpy(X[start : start + batch_size]))
        predicted = torch.argmax(logits, dim=1).numpy()
        predictions[start : start + batch_size] = predicted
    return predictions


def evaluate_multiclass_classification(
    *,
    train_embeddings: ParquetOrTable,
    validation_embeddings: ParquetOrTable,
    test_embeddings: ParquetOrTable,
    train_config: TrainConfig = DEFAULT_SUPERVISED_TRAIN_CONFIG,
    model_config: TwoLayerReLUNetConfig | None = None,
) -> MulticlassClassificationEvalResult:
    """Train a ReLU model with cross-entropy and score macro-F1 and accuracy.

    Columns are ``embedding`` and string ``label``. The label vocabulary
    is fit on the training split only. Early stopping stays off unless
    ``train_config.early_stopping_patience`` is set; then the lowest validation
    loss selects the checkpoint and training may stop early.
    """
    X_train, train_labels = load_embeddings_and_labels(
        train_embeddings, default_name="train_embeddings"
    )
    X_val, validation_labels = load_embeddings_and_labels(
        validation_embeddings, default_name="validation_embeddings"
    )
    X_test, test_labels = load_embeddings_and_labels(
        test_embeddings, default_name="test_embeddings"
    )
    input_dim = require_matching_embedding_dim(
        X_train, {"validation": X_val, "test": X_test}
    )

    # encode_labels is called once per split against the training vocabulary.
    label_names = tuple(sorted(set(train_labels)))
    if len(label_names) < MIN_CLASSES:
        raise ValueError(
            "Multiclass training labels must include at least two classes, "
            f"but found {len(label_names)}."
        )
    y_train = encode_labels(
        train_labels, label_names, source_label(train_embeddings, "train_embeddings")
    )
    y_validation = encode_labels(
        validation_labels,
        label_names,
        source_label(validation_embeddings, "validation_embeddings"),
    )
    y_test = encode_labels(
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
    n_classes = len(label_names)
    macro_f1_train, accuracy_train = multiclass_scores(y_train, y_train_pred, n_classes)
    macro_f1_validation, accuracy_validation = multiclass_scores(
        y_validation, y_validation_pred, n_classes
    )
    macro_f1_test, accuracy_test = multiclass_scores(y_test, y_test_pred, n_classes)
    return MulticlassClassificationEvalResult(
        macro_f1_train=macro_f1_train,
        macro_f1_validation=macro_f1_validation,
        macro_f1_test=macro_f1_test,
        accuracy_train=accuracy_train,
        accuracy_validation=accuracy_validation,
        accuracy_test=accuracy_test,
        n_train=int(X_train.shape[0]),
        n_validation=int(X_val.shape[0]),
        n_test=int(X_test.shape[0]),
        n_classes=n_classes,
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
