"""Tests for training a binary classifier on frozen embeddings."""

import numpy as np
import pytest

from embeval.small_nn_modeling import (
    TrainConfig,
    TwoLayerReLUNet,
    TwoLayerReLUNetConfig,
)
from embeval.tasks.binary_classification.eval import predict, train


def test_train_returns_finite_predictions() -> None:
    config = TwoLayerReLUNetConfig(input_dim=32, hidden_dim=16)
    model = TwoLayerReLUNet(config)
    rng = np.random.default_rng(42)
    X = rng.standard_normal((64, 32)).astype(np.float32) * 0.1
    y = rng.random(64) > 0.5
    train_cfg = TrainConfig(num_epochs=1, batch_size=16)
    result = train(train_cfg, model, X, y)
    assert result.early_stopping is None
    assert result.epochs_trained == 1
    pred = predict(model, X)
    assert pred.shape == (64,)
    assert np.isfinite(pred).all()
    assert (pred >= 0).all() and (pred <= 1).all()


def test_predict_output_length() -> None:
    config = TwoLayerReLUNetConfig(input_dim=16, hidden_dim=8)
    model = TwoLayerReLUNet(config)
    X = np.random.randn(7, 16).astype(np.float32) * 0.01
    pred = predict(model, X)
    assert len(pred) == 7
    assert np.isfinite(pred).all()


def test_train_raises_when_batch_size_too_large_for_dataset() -> None:
    config = TwoLayerReLUNetConfig(input_dim=8, hidden_dim=4)
    model = TwoLayerReLUNet(config)
    X = np.random.randn(3, 8).astype(np.float32) * 0.01
    y = np.asarray([True, False, True])

    with pytest.raises(ValueError, match="is too large for n_train"):
        train(TrainConfig(num_epochs=1, batch_size=16), model, X, y)

    X_small = np.random.randn(20, 8).astype(np.float32) * 0.01
    y_small = np.asarray([i % 2 == 0 for i in range(20)])
    with pytest.raises(ValueError, match="full batches per epoch"):
        train(TrainConfig(num_epochs=1, batch_size=8), model, X_small, y_small)


def test_validation_split_does_not_enable_early_stopping() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((32, 8)).astype(np.float32) * 0.1
    y = (X[:, 0] > 0).astype(np.float32)
    model = TwoLayerReLUNet(TwoLayerReLUNetConfig(input_dim=8, hidden_dim=8))
    config = TrainConfig(num_epochs=2, batch_size=8)
    result = train(config, model, X, y, X, y)
    assert result.early_stopping is None
    assert result.epochs_trained == config.num_epochs


def test_early_stopping_patience_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        TrainConfig(num_epochs=1, early_stopping_patience=0)


def test_early_stopping_requires_a_validation_split() -> None:
    model = TwoLayerReLUNet(TwoLayerReLUNetConfig(input_dim=4, hidden_dim=4))
    X = np.ones((16, 4), dtype=np.float32)
    y = np.zeros(16, dtype=np.float32)
    config = TrainConfig(num_epochs=1, batch_size=4, early_stopping_patience=1)
    with pytest.raises(ValueError, match="requires a validation split"):
        train(config, model, X, y)


def test_early_stopping_keeps_checkpoint_before_the_last_epoch() -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((64, 8)).astype(np.float32) * 0.1
    y = (X[:, 0] > 0).astype(np.float32)
    X_val = X.copy()
    y_val = 1.0 - y
    model = TwoLayerReLUNet(TwoLayerReLUNetConfig(input_dim=8, hidden_dim=16))
    config = TrainConfig(
        num_epochs=6,
        batch_size=16,
        optimizer_lr=1e-1,
        early_stopping_patience=1,
    )
    result = train(config, model, X, y, X_val, y_val)

    stopping = result.early_stopping
    assert stopping is not None
    assert result.epochs_trained < config.num_epochs
    assert stopping.best_epoch < result.epochs_trained - 1
    assert stopping.best_epoch == min(
        range(len(stopping.val_losses)), key=stopping.val_losses.__getitem__
    )
    assert stopping.val_losses[-1] > stopping.best_val_loss, stopping.val_losses
