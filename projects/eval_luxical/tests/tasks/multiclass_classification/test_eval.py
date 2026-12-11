"""Tests for multiclass featurization models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from embeval.small_nn_modeling import (
    TrainConfig,
    TwoLayerReLUNet,
    TwoLayerReLUNetConfig,
)
from embeval.tasks.multiclass_classification.eval import (
    _mean_cross_entropy_loss,
    evaluate_multiclass_classification,
    load_embeddings_and_labels,
    multiclass_scores,
    predict,
    train,
)

LABELS = ("bird", "cat", "dog")


def _write_parquet(path: Path, embeddings: np.ndarray, labels: list[str]) -> None:
    embedding_column = pa.FixedSizeListArray.from_arrays(
        pa.array(embeddings.reshape(-1), type=pa.float32()),
        embeddings.shape[1],
    )
    table = pa.table(
        {
            "embedding": embedding_column,
            "label": pa.array(labels, type=pa.string()),
        }
    )
    pq.write_table(table, path)


def _signal_embeddings(class_index: np.ndarray, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(scale=0.05, size=(class_index.shape[0], dim)).astype(
        np.float32
    )
    embeddings[np.arange(class_index.shape[0]), class_index] += 1.0
    return embeddings


def test_multiclass_scores_match_known_values() -> None:
    y_true = np.array([0, 1, 2, 0], dtype=np.int64)
    y_pred = np.array([0, 1, 2, 1], dtype=np.int64)
    macro_f1, accuracy = multiclass_scores(y_true, y_pred, n_classes=3)
    assert accuracy == pytest.approx(0.75)
    assert macro_f1 == pytest.approx(7 / 9)


def test_forward_output_shape() -> None:
    model = TwoLayerReLUNet(
        TwoLayerReLUNetConfig(input_dim=6, hidden_dim=4, output_dim=3)
    )
    output = model(torch.randn(5, 6))
    assert output.shape == (5, 3)


def test_load_embeddings_and_labels_reads_strings(tmp_path: Path) -> None:
    embeddings = np.ones((2, 3), dtype=np.float32)
    path = tmp_path / "labels.parquet"
    _write_parquet(path, embeddings, ["dog", "cat"])
    loaded_embeddings, labels = load_embeddings_and_labels(path)
    assert loaded_embeddings.shape == (2, 3)
    assert labels == ["dog", "cat"]


def test_load_rejects_empty_label(tmp_path: Path) -> None:
    path = tmp_path / "empty.parquet"
    _write_parquet(path, np.ones((1, 2), dtype=np.float32), [""])
    with pytest.raises(ValueError, match="non-empty strings"):
        load_embeddings_and_labels(path)


def test_unknown_validation_label_raises(tmp_path: Path) -> None:
    embeddings = np.ones((4, 3), dtype=np.float32)
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    test_path = tmp_path / "test.parquet"
    _write_parquet(train_path, embeddings, ["cat", "dog", "cat", "dog"])
    _write_parquet(val_path, embeddings[:2], ["cat", "bird"])
    _write_parquet(test_path, embeddings[:2], ["cat", "dog"])
    with pytest.raises(ValueError, match="absent from the training set"):
        evaluate_multiclass_classification(
            train_embeddings=train_path,
            validation_embeddings=val_path,
            test_embeddings=test_path,
            train_config=TrainConfig(num_epochs=1, batch_size=2),
        )


def test_mismatched_embedding_dim_raises(tmp_path: Path) -> None:
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    test_path = tmp_path / "test.parquet"
    _write_parquet(train_path, np.ones((4, 3), dtype=np.float32), ["cat", "dog"] * 2)
    _write_parquet(val_path, np.ones((4, 3), dtype=np.float32), ["cat", "dog"] * 2)
    _write_parquet(test_path, np.ones((4, 2), dtype=np.float32), ["cat", "dog"] * 2)
    with pytest.raises(ValueError, match="embedding dimensions must match"):
        evaluate_multiclass_classification(
            train_embeddings=train_path,
            validation_embeddings=val_path,
            test_embeddings=test_path,
            train_config=TrainConfig(num_epochs=1, batch_size=2),
        )


def test_train_raises_when_no_optimizer_steps_occur() -> None:
    model = TwoLayerReLUNet(
        TwoLayerReLUNetConfig(input_dim=4, hidden_dim=4, output_dim=2)
    )
    X = np.ones((3, 4), dtype=np.float32)
    y = np.array([0, 1, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="is too large for n_train"):
        train(
            TrainConfig(num_epochs=1, batch_size=16),
            model,
            X,
            y,
            X,
            y,
        )


def test_early_stopping_selects_checkpoint_before_last_epoch() -> None:
    class_index = np.arange(48) % 3
    X = _signal_embeddings(class_index, dim=8, seed=0)
    y_train = class_index.astype(np.int64)
    y_val = ((class_index + 1) % 3).astype(np.int64)
    model = TwoLayerReLUNet(
        TwoLayerReLUNetConfig(input_dim=8, hidden_dim=16, output_dim=3, init_seed=0)
    )
    config = TrainConfig(
        num_epochs=6,
        batch_size=12,
        optimizer_lr=1e-1,
        early_stopping_patience=1,
        seed=0,
    )
    result = train(config, model, X, y_train, X, y_val)

    stopping = result.early_stopping
    assert stopping is not None
    assert result.epochs_trained < config.num_epochs
    assert stopping.best_epoch < config.num_epochs - 1
    assert stopping.best_epoch < result.epochs_trained - 1
    assert stopping.best_epoch == min(
        range(len(stopping.val_losses)), key=stopping.val_losses.__getitem__
    )
    assert stopping.val_losses[-1] > stopping.best_val_loss, stopping.val_losses
    restored = _mean_cross_entropy_loss(model, X, y_val, config.batch_size)
    assert restored == pytest.approx(stopping.best_val_loss)
    assert predict(model, X).shape == (48,)


def test_eval_reports_validation_and_test_metrics(tmp_path: Path) -> None:
    class_index = np.arange(48) % 3
    X_train = _signal_embeddings(class_index, dim=8, seed=1)
    X_val = _signal_embeddings(class_index, dim=8, seed=2)
    X_test = _signal_embeddings(class_index, dim=8, seed=3)
    train_labels = [LABELS[index] for index in class_index]
    val_labels = [LABELS[(index + 1) % 3] for index in class_index]
    test_labels = [LABELS[index] for index in class_index]
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    test_path = tmp_path / "test.parquet"
    _write_parquet(train_path, X_train, train_labels)
    _write_parquet(val_path, X_val, val_labels)
    _write_parquet(test_path, X_test, test_labels)
    config = TrainConfig(
        num_epochs=6,
        batch_size=12,
        optimizer_lr=1e-1,
        early_stopping_patience=1,
    )
    result = evaluate_multiclass_classification(
        train_embeddings=train_path,
        validation_embeddings=val_path,
        test_embeddings=test_path,
        train_config=config,
        model_config=TwoLayerReLUNetConfig(
            input_dim=8, hidden_dim=16, output_dim=3, init_seed=0
        ),
    )

    assert result.label_names == LABELS
    assert result.n_classes == 3
    assert result.n_train == result.n_validation == result.n_test == 48
    stopping = result.early_stopping
    assert stopping is not None
    assert result.epochs_trained < config.num_epochs
    assert stopping.best_epoch < result.epochs_trained - 1
    assert 0.0 <= result.macro_f1_validation <= 1.0
    assert 0.0 <= result.accuracy_test <= 1.0
    frame = result.metrics_frame()
    assert frame.iloc[0]["macro_f1_test"] == result.macro_f1_test
    assert frame.iloc[0]["accuracy_validation"] == result.accuracy_validation
    assert int(frame.iloc[0]["best_epoch"]) == stopping.best_epoch
