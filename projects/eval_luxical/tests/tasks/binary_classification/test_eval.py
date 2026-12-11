"""Tests for binary_classification.eval."""

from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from embeval.small_nn_modeling import TrainConfig, TwoLayerReLUNet
from embeval.tasks.binary_classification.eval import (
    _mean_bce_with_logits_loss,
    evaluate_binary_classification,
    load_embeddings_and_labels,
)


def _write_embedding_parquet(path: Path, emb: np.ndarray, y: np.ndarray) -> None:
    emb_col = pa.FixedSizeListArray.from_arrays(
        pa.array(emb.ravel(), type=pa.float32()), emb.shape[1]
    )
    table = pa.table({"embedding": emb_col, "label": y.astype(np.float32)})
    pq.write_table(table, path)


def test_load_embeddings_and_labels() -> None:
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((5, 4)).astype(np.float32)
    y = np.array([1, 0, 1, 0, 1], dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "emb.parquet"
        _write_embedding_parquet(path, emb, y)
        X_loaded, y_loaded = load_embeddings_and_labels(str(path))

    assert X_loaded.shape == (5, 4)
    assert y_loaded.shape == (5,)
    np.testing.assert_array_equal(y_loaded, y)


def test_evaluate_binary_classification() -> None:
    rng = np.random.default_rng(1)
    X_train = rng.standard_normal((64, 8)).astype(np.float32)
    y_train = (rng.random(64) > 0.5).astype(np.float32)
    X_test = rng.standard_normal((32, 8)).astype(np.float32)
    y_test = (rng.random(32) > 0.5).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        train_path = Path(tmp) / "train_emb.parquet"
        test_path = Path(tmp) / "test_emb.parquet"
        _write_embedding_parquet(train_path, X_train, y_train)
        _write_embedding_parquet(test_path, X_test, y_test)

        result = evaluate_binary_classification(
            train_embeddings=train_path,
            test_embeddings=test_path,
            train_config=TrainConfig(num_epochs=1, batch_size=16),
        )

    assert isinstance(result.model, TwoLayerReLUNet)
    assert result.n_train == 64
    assert result.n_test == 32
    assert result.y_train_pred.shape == (64,)
    assert result.y_test_pred.shape == (32,)
    assert -1 <= result.gini_score_train <= 1
    assert -1 <= result.gini_score_test <= 1
    frame = result.metrics_frame()
    assert list(frame.columns) == [
        "gini_score_train",
        "gini_score_test",
        "n_train",
        "n_test",
    ]
    assert frame.iloc[0]["gini_score_train"] == result.gini_score_train
    assert frame.iloc[0]["gini_score_test"] == result.gini_score_test
    assert result.early_stopping is None
    assert result.gini_score_validation is None
    assert result.y_val_pred is None
    assert result.epochs_trained == 1


def test_load_embeddings_and_labels_rejects_non_binary_labels() -> None:
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((5, 4)).astype(np.float32)
    y = np.array([0.0, 1.0, 0.5, 1.0, 0.0], dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "emb.parquet"
        _write_embedding_parquet(path, emb, y)
        with pytest.raises(ValueError, match="must be binary"):
            load_embeddings_and_labels(str(path))


def test_run_binary_classification_eval_rejects_mismatched_embedding_dims() -> None:
    rng = np.random.default_rng(1)
    train_emb = rng.standard_normal((32, 8)).astype(np.float32)
    test_emb = rng.standard_normal((16, 7)).astype(np.float32)
    train_y = (rng.random(32) > 0.5).astype(np.float32)
    test_y = (rng.random(16) > 0.5).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        train_path = Path(tmp) / "train_emb.parquet"
        test_path = Path(tmp) / "test_emb.parquet"
        _write_embedding_parquet(train_path, train_emb, train_y)
        _write_embedding_parquet(test_path, test_emb, test_y)

        with pytest.raises(ValueError, match="embedding dimensions must match"):
            evaluate_binary_classification(
                train_embeddings=train_path,
                test_embeddings=test_path,
                train_config=TrainConfig(num_epochs=1, batch_size=16),
            )


def test_validation_early_stopping_restores_checkpoint_before_last_epoch() -> None:
    rng = np.random.default_rng(0)
    X_train = rng.standard_normal((64, 8)).astype(np.float32) * 0.1
    y_train = (X_train[:, 0] > 0).astype(np.float32)
    X_val = X_train.copy()
    y_val = 1.0 - y_train
    X_test = rng.standard_normal((32, 8)).astype(np.float32) * 0.1
    y_test = (X_test[:, 0] > 0).astype(np.float32)
    train_config = TrainConfig(
        num_epochs=6,
        batch_size=16,
        optimizer_lr=1e-1,
        early_stopping_patience=1,
    )

    with tempfile.TemporaryDirectory() as tmp:
        train_path = Path(tmp) / "train.parquet"
        val_path = Path(tmp) / "val.parquet"
        test_path = Path(tmp) / "test.parquet"
        _write_embedding_parquet(train_path, X_train, y_train)
        _write_embedding_parquet(val_path, X_val, y_val)
        _write_embedding_parquet(test_path, X_test, y_test)
        result = evaluate_binary_classification(
            train_embeddings=train_path,
            test_embeddings=test_path,
            validation_embeddings=val_path,
            train_config=train_config,
        )

    stopping = result.early_stopping
    assert stopping is not None
    assert result.n_validation == 64
    assert result.y_val_pred is not None
    assert result.y_val_pred.shape == (64,)
    assert result.gini_score_validation is not None
    assert result.epochs_trained < train_config.num_epochs
    assert stopping.best_epoch < train_config.num_epochs - 1
    assert stopping.best_epoch < result.epochs_trained - 1
    restored_loss = _mean_bce_with_logits_loss(
        result.model, X_val, y_val, train_config.batch_size
    )
    assert restored_loss == pytest.approx(stopping.best_val_loss)
    frame = result.metrics_frame()
    assert frame.iloc[0]["gini_score_validation"] == result.gini_score_validation
    assert frame.iloc[0]["best_epoch"] == stopping.best_epoch
    assert frame.iloc[0]["epochs_trained"] == result.epochs_trained
