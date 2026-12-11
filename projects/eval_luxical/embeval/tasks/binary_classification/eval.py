"""Binary classification evaluation from pre-embedded parquet inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from embeval._parquet_utils import (
    ParquetOrTable,
    pa_vector_column_to_np_matrix,
    resolve_schema,
    resolve_table,
    validate_embedding_column_schema,
    validate_numeric_column_schema,
)
from embeval.small_nn_modeling import (
    DEFAULT_BINARY_TRAIN_CONFIG,
    EarlyStoppingResult,
    TrainConfig,
    TrainResult,
    TwoLayerReLUNet,
    TwoLayerReLUNetConfig,
    build_two_layer_relu,
    require_matching_embedding_dim,
    train as train_small_nn,
)
from embeval.tasks.binary_classification.eval_metrics import binary_classification_gini


def validate_classification_embedding_schema(
    embedding_parquet: ParquetOrTable,
) -> None:
    schema, label = resolve_schema(embedding_parquet)
    validate_embedding_column_schema(schema, label, "embedding")
    validate_numeric_column_schema(schema, label, "label")


def load_embeddings_and_labels(
    embedding_parquet: ParquetOrTable,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Load feature matrix and labels from parquet or table with columns: embedding, label."""
    validate_classification_embedding_schema(embedding_parquet)
    table, p = resolve_table(embedding_parquet, columns=["embedding", "label"])
    X = pa_vector_column_to_np_matrix(table.column("embedding")).copy()

    label_column = table.column("label")
    if label_column.null_count > 0:
        raise ValueError(f"{p} label column cannot contain null values.")
    y = np.asarray(
        label_column.combine_chunks().to_numpy(zero_copy_only=False),
        dtype=np.float32,
    ).copy()
    if not np.isfinite(y).all():
        raise ValueError(f"{p} label column must contain only finite values.")
    if not np.all(np.isin(np.unique(y), [0.0, 1.0])):
        raise ValueError(f"{p} label column must be binary (0/1 or bool).")

    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{p} has {X.shape[0]} embeddings but {y.shape[0]} labels.")
    return X, y


@dataclass(frozen=True, kw_only=True)
class BinaryClassificationEvalResult:
    """Fitted classifier plus the scores needed to reuse or report it.

    ``early_stopping`` is set only when ``early_stopping_patience`` is set and a
    validation split selected the checkpoint. Validation predictions stay on
    this result either way.
    """

    gini_score_train: float
    gini_score_test: float
    n_train: int
    n_test: int
    model: TwoLayerReLUNet
    y_train_pred: NDArray[np.float32]
    y_test_pred: NDArray[np.float32]
    y_train_binary: NDArray[np.int32]
    y_test_binary: NDArray[np.int32]
    epochs_trained: int
    gini_score_validation: float | None = None
    n_validation: int | None = None
    y_val_pred: NDArray[np.float32] | None = None
    y_val_binary: NDArray[np.int32] | None = None
    early_stopping: EarlyStoppingResult | None = None

    def metrics_frame(self) -> pd.DataFrame:
        """One-row metrics table for reporting."""
        stopping = self.early_stopping
        row: dict[str, float | int | None] = {
            "gini_score_train": self.gini_score_train,
            "gini_score_validation": self.gini_score_validation,
            "gini_score_test": self.gini_score_test,
            "n_train": self.n_train,
            "n_validation": self.n_validation,
            "n_test": self.n_test,
            "best_epoch": None if stopping is None else stopping.best_epoch,
            "epochs_trained": None if stopping is None else self.epochs_trained,
            "best_val_loss": None if stopping is None else stopping.best_val_loss,
        }
        return pd.DataFrame(
            [{key: value for key, value in row.items() if value is not None}]
        )


def _batch_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits.reshape(-1), targets)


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
    for start in range(0, n_rows, batch_size):
        logits = model(torch.from_numpy(X[start : start + batch_size])).reshape(-1)
        batch_targets = torch.from_numpy(targets[start : start + batch_size])
        total_loss += F.binary_cross_entropy_with_logits(
            logits, batch_targets, reduction="sum"
        ).item()
    return total_loss / n_rows


def train(
    config: TrainConfig,
    model: TwoLayerReLUNet,
    X: NDArray[np.float32],
    y: NDArray[np.bool_] | NDArray[np.float32],
    X_val: NDArray[np.float32] | None = None,
    y_val: NDArray[np.bool_] | NDArray[np.float32] | None = None,
) -> TrainResult:
    """Train ``model`` with binary cross-entropy."""
    targets = np.asarray(y, dtype=np.float32)
    val_targets = None if y_val is None else np.asarray(y_val, dtype=np.float32)
    return train_small_nn(
        config=config,
        model=model,
        X=X,
        y=targets,
        batch_loss=_batch_bce_with_logits,
        X_val=X_val,
        y_val=val_targets,
        validation_loss=_mean_bce_with_logits_loss,
    )


@torch.inference_mode()
def predict(
    model: TwoLayerReLUNet, X: NDArray[np.float32], batch_size: int = 8 * 1024
) -> NDArray[np.float32]:
    res = np.zeros(X.shape[0], dtype=np.float32)
    for i in range(0, X.shape[0], batch_size):
        X_batch = torch.from_numpy(X[i : i + batch_size])
        res[i : i + batch_size] = torch.sigmoid(model(X_batch)).reshape(-1).numpy()
    return res


def evaluate_binary_classification(
    *,
    train_embeddings: ParquetOrTable,
    test_embeddings: ParquetOrTable,
    train_config: TrainConfig = DEFAULT_BINARY_TRAIN_CONFIG,
    model_config: TwoLayerReLUNetConfig | None = None,
    validation_embeddings: ParquetOrTable | None = None,
) -> BinaryClassificationEvalResult:
    """Train a ReLU classifier and return it with train and test Gini.

    ``validation_embeddings`` is scored after training. It selects the
    checkpoint only when ``train_config.early_stopping_patience`` is set.
    Passing the split alone leaves early stopping off.
    """
    X_train, y_train = load_embeddings_and_labels(train_embeddings)
    X_test, y_test = load_embeddings_and_labels(test_embeddings)
    validation = (
        None
        if validation_embeddings is None
        else load_embeddings_and_labels(validation_embeddings)
    )
    splits = {"test": X_test}
    if validation is not None:
        splits["validation"] = validation[0]
    require_matching_embedding_dim(X_train, splits)
    model = build_two_layer_relu(
        model_config,
        input_dim=int(X_train.shape[1]),
        output_dim=1,
        default_init_seed=train_config.seed,
    )
    X_val = None if validation is None else validation[0]
    y_val = None if validation is None else validation[1]
    train_result = train(
        config=train_config,
        model=model,
        X=X_train,
        y=y_train,
        X_val=X_val,
        y_val=y_val,
    )

    y_train_pred = predict(model, X_train)
    y_test_pred = predict(model, X_test)
    y_train_binary = (y_train > 0.5).astype(np.int32)
    y_test_binary = (y_test > 0.5).astype(np.int32)
    gini_score_validation: float | None = None
    n_validation: int | None = None
    y_val_pred: NDArray[np.float32] | None = None
    y_val_binary: NDArray[np.int32] | None = None
    if validation is not None:
        X_val, y_val = validation
        y_val_pred = predict(model, X_val)
        y_val_binary = (y_val > 0.5).astype(np.int32)
        gini_score_validation = float(
            binary_classification_gini(y_val_binary, y_val_pred)
        )
        n_validation = int(X_val.shape[0])
    return BinaryClassificationEvalResult(
        gini_score_train=float(
            binary_classification_gini(y_train_binary, y_train_pred)
        ),
        gini_score_test=float(binary_classification_gini(y_test_binary, y_test_pred)),
        n_train=int(X_train.shape[0]),
        n_test=int(X_test.shape[0]),
        model=model,
        y_train_pred=y_train_pred,
        y_test_pred=y_test_pred,
        y_train_binary=y_train_binary,
        y_test_binary=y_test_binary,
        epochs_trained=train_result.epochs_trained,
        gini_score_validation=gini_score_validation,
        n_validation=n_validation,
        y_val_pred=y_val_pred,
        y_val_binary=y_val_binary,
        early_stopping=train_result.early_stopping,
    )
