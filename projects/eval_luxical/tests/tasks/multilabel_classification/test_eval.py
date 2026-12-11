"""Tests for multilabel featurization models."""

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
from embeval.tasks.multilabel_classification.eval import (
    _mean_bce_with_logits_loss,
    binarize_probabilities,
    choose_decision_threshold,
    evaluate_multilabel_classification,
    load_embeddings_and_label_lists,
    multilabel_f1_scores,
    precision_at_k,
    train,
)

LABELS = ("x", "y", "z")


def _embedding_column(embeddings: np.ndarray) -> pa.FixedSizeListArray:
    return pa.FixedSizeListArray.from_arrays(
        pa.array(embeddings.reshape(-1), type=pa.float32()),
        embeddings.shape[1],
    )


def _write_parquet(path: Path, embeddings: np.ndarray, labels: list[list[str]]) -> None:
    table = pa.table(
        {
            "embedding": _embedding_column(embeddings),
            "labels": pa.array(labels, type=pa.list_(pa.string())),
        }
    )
    pq.write_table(table, path)


def _lists_from_matrix(matrix: np.ndarray) -> list[list[str]]:
    return [
        [LABELS[j] for j in range(matrix.shape[1]) if row[j] > 0.5] for row in matrix
    ]


def test_decision_threshold_is_chosen_on_micro_f1() -> None:
    y_true = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.int32)
    scores = np.array([[0.40, 0.10], [0.30, 0.05], [0.10, 0.35]], dtype=np.float32)
    threshold = choose_decision_threshold(y_true, scores)
    assert threshold < 0.5
    default_f1, _macro = multilabel_f1_scores(y_true, binarize_probabilities(scores))
    tuned_f1, _macro = multilabel_f1_scores(
        y_true, binarize_probabilities(scores, threshold)
    )
    assert tuned_f1 > default_f1


def test_tied_micro_f1_keeps_the_cutoff_near_one_half() -> None:
    y_true = np.array([[1, 0], [0, 1]], dtype=np.int32)
    scores = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    assert choose_decision_threshold(y_true, scores) == 0.5


def test_decision_threshold_matches_grid_enumeration_on_boundary_ties() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, size=(40, 6), dtype=np.int32)
    # Include exact hundredth boundary values to verify >= tie handling.
    scores = np.round(rng.random((40, 6), dtype=np.float32), 2)
    chosen = choose_decision_threshold(y_true, scores)
    best_threshold = 0.5
    best_f1 = -1.0
    best_distance = 0.0
    for step in range(1, 100):
        threshold = round(step / 100, 2)
        micro_f1, _macro = multilabel_f1_scores(
            y_true, binarize_probabilities(scores, threshold)
        )
        distance = abs(threshold - 0.5)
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
    assert chosen == best_threshold


def test_precision_at_3_and_f1() -> None:
    y_true = np.array([[1, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    y_score = np.array([[0.9, 0.8, 0.1, 0.0], [0.2, 0.1, 0.7, 0.6]], dtype=np.float32)
    assert precision_at_k(y_true, y_score, k=3) == pytest.approx(0.5)
    two_label_true = np.array([[1, 0], [1, 1]], dtype=np.int32)
    two_label_score = np.array([[0.2, 0.8], [0.4, 0.6]], dtype=np.float32)
    assert precision_at_k(two_label_true, two_label_score, k=3) == pytest.approx(0.75)
    y_pred = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int32)
    micro_f1, macro_f1 = multilabel_f1_scores(y_true, y_pred)
    assert micro_f1 == pytest.approx(6 / 7)
    assert 0.0 <= macro_f1 <= 1.0


def test_forward_output_shape() -> None:
    model = TwoLayerReLUNet(
        TwoLayerReLUNetConfig(input_dim=5, hidden_dim=4, output_dim=3)
    )
    assert model(torch.randn(6, 5)).shape == (6, 3)


def test_load_label_lists(tmp_path: Path) -> None:
    path = tmp_path / "labels.parquet"
    embeddings = np.ones((2, 3), dtype=np.float32)
    _write_parquet(path, embeddings, [["x", "y"], []])
    loaded, labels = load_embeddings_and_label_lists(path)
    assert loaded.shape == (2, 3)
    assert labels == [["x", "y"], []]


def test_load_rejects_non_list_labels(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    table = pa.table(
        {
            "embedding": _embedding_column(np.ones((1, 2), dtype=np.float32)),
            "labels": pa.array(["x"], type=pa.string()),
        }
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="variable-length list"):
        load_embeddings_and_label_lists(path)


def test_unknown_label_raises(tmp_path: Path) -> None:
    embeddings = np.ones((4, 3), dtype=np.float32)
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    test_path = tmp_path / "test.parquet"
    _write_parquet(train_path, embeddings, [["x"], ["y"], ["x"], ["z"]])
    _write_parquet(val_path, embeddings[:2], [["x"], ["missing"]])
    _write_parquet(test_path, embeddings[:2], [["y"], ["z"]])
    with pytest.raises(ValueError, match="absent from the training set"):
        evaluate_multilabel_classification(
            train_embeddings=train_path,
            validation_embeddings=val_path,
            test_embeddings=test_path,
            train_config=TrainConfig(num_epochs=1, batch_size=2),
        )


def test_early_stopping_selects_checkpoint_before_last_epoch(tmp_path: Path) -> None:
    # One hot dimension per class, plus noise, so the model can separate them.
    n = 48
    class_index = np.arange(n) % 3
    rng = np.random.default_rng(0)
    X = rng.normal(scale=0.05, size=(n, 8)).astype(np.float32)
    X[np.arange(n), class_index] += 1.0
    y_train_matrix = np.zeros((n, 3), dtype=np.float32)
    y_train_matrix[np.arange(n), class_index] = 1.0
    y_val_matrix = (1.0 - y_train_matrix).astype(np.float32)
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    test_path = tmp_path / "test.parquet"
    _write_parquet(train_path, X, _lists_from_matrix(y_train_matrix))
    _write_parquet(val_path, X, _lists_from_matrix(y_val_matrix))
    _write_parquet(test_path, X, _lists_from_matrix(y_train_matrix))
    config = TrainConfig(
        num_epochs=6,
        batch_size=12,
        optimizer_lr=1e-1,
        early_stopping_patience=1,
        seed=0,
    )
    model = TwoLayerReLUNet(
        TwoLayerReLUNetConfig(input_dim=8, hidden_dim=16, output_dim=3, init_seed=0)
    )
    direct = train(config, model, X, y_train_matrix, X, y_val_matrix)
    stopping = direct.early_stopping
    assert stopping is not None
    assert direct.epochs_trained < config.num_epochs
    assert stopping.best_epoch < direct.epochs_trained - 1
    assert stopping.val_losses[-1] > stopping.best_val_loss, stopping.val_losses
    restored = _mean_bce_with_logits_loss(model, X, y_val_matrix, config.batch_size)
    assert restored == pytest.approx(stopping.best_val_loss)

    result = evaluate_multilabel_classification(
        train_embeddings=train_path,
        validation_embeddings=val_path,
        test_embeddings=test_path,
        train_config=config,
        model_config=TwoLayerReLUNetConfig(
            input_dim=8, hidden_dim=16, output_dim=3, init_seed=0
        ),
    )
    assert result.label_names == LABELS
    assert result.n_labels == 3
    eval_stopping = result.early_stopping
    assert eval_stopping is not None
    assert result.epochs_trained < config.num_epochs
    assert eval_stopping.best_epoch < result.epochs_trained - 1
    assert 0.0 <= result.micro_f1_test <= 1.0
    assert 0.0 <= result.macro_f1_validation <= 1.0
    assert 0.0 <= result.precision_at_3_test <= 1.0
    frame = result.metrics_frame()
    assert (
        frame.iloc[0]["precision_at_3_validation"] == result.precision_at_3_validation
    )
    assert frame.iloc[0]["micro_f1_test"] == result.micro_f1_test
    assert frame.iloc[0]["decision_threshold"] == result.decision_threshold
    assert result.decision_threshold == choose_decision_threshold(
        result.y_validation, result.y_validation_pred
    )
    test_f1, _macro = multilabel_f1_scores(
        result.y_test,
        binarize_probabilities(result.y_test_pred, result.decision_threshold),
    )
    assert test_f1 == pytest.approx(result.micro_f1_test)
    assert int(frame.iloc[0]["best_epoch"]) == eval_stopping.best_epoch
