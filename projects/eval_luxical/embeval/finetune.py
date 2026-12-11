"""Fine-tune a Luxical projector and a ReLU head on raw text.

The tokenizer, ngram vocabulary, and IDF stay frozen. Each split is tokenized
and sharded once; later epochs only slice or gather those bags on CPU.
Gradients update the projector and the classification head.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

import numba
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from numpy.typing import NDArray
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from embeval._parquet_utils import (
    parquet_fspath,
    read_parquet_schema,
    validate_numeric_column_schema,
    validate_string_column_schema,
    validate_string_list_column_schema,
)
from embeval.small_nn_modeling import (
    DEFAULT_BINARY_TRAIN_CONFIG,
    MIN_BATCHES_PER_EPOCH,
    BatchLoss,
    EarlyStoppingResult,
    TrainConfig,
    TrainResult,
    TwoLayerReLUNet,
    TwoLayerReLUNetConfig,
    ValidationLoss,
    build_two_layer_relu,
    train as train_head,
)
from embeval.tasks.binary_classification.eval import (
    BinaryClassificationEvalResult,
    _batch_bce_with_logits as _binary_batch_loss,
    _mean_bce_with_logits_loss as _binary_validation_loss,
    predict as predict_binary,
)
from embeval.tasks.binary_classification.eval_metrics import binary_classification_gini
from embeval.tasks.multiclass_classification.eval import (
    MIN_CLASSES,
    MulticlassClassificationEvalResult,
    _batch_cross_entropy,
    _mean_cross_entropy_loss,
    encode_labels,
    multiclass_scores,
    predict as predict_multiclass,
)
from embeval.tasks.multilabel_classification.eval import (
    MultilabelClassificationEvalResult,
    _batch_bce_with_logits as _multilabel_batch_loss,
    _mean_bce_with_logits_loss as _multilabel_validation_loss,
    _score_split,
    choose_decision_threshold,
    encode_label_lists,
    predict as predict_multilabel,
)
from luxical.checkpoints import save_model
from luxical.model import LuxicalEmbeddingModel
from luxical.sparse_to_dense import ShardedCsrBatch, SparseToDenseNetwork, TierCsrBatch

logger = logging.getLogger(__name__)

DEFAULT_PROJECTOR_LR = 1e-4
DEFAULT_BAG_LR = DEFAULT_PROJECTOR_LR
LARGE_FINETUNE_TRAIN_ROWS = 20_000
DEFAULT_FINETUNE_EPOCHS = 150
DEFAULT_FINETUNE_PATIENCE = 10
DEFAULT_WARM_START_LR = 1e-2
ADAM_EPS = 1e-8
HEAD_CHECKPOINT_FILENAME = "head.pt"
_TEXT_COLUMN = "text"
_TARGET_COLUMN = "target"
_SMALL_POOL_BATCH_CAP = 4096
_MEDIUM_POOL_BATCH_SIZE = 1024
_LARGE_POOL_BATCH_SIZE = 4096

Labels = NDArray[np.float32] | NDArray[np.int64]
Snapshot = tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]


class _ScoredModel(Protocol):
    @property
    def model(self) -> TwoLayerReLUNet: ...

    def metrics_frame(self) -> pd.DataFrame: ...


E = TypeVar("E", bound=_ScoredModel)


@dataclass(frozen=True, kw_only=True)
class FinetuneConfig:
    """Tied-beta AdamW settings for CPU joint projector and ReLU-head training.

    ``train`` is the joint-phase head schedule. Early stopping stays off unless
    ``train.early_stopping_patience`` is set, and then it restores the lowest
    validation loss. ``projector_lr`` applies to the dense tower.
    ``bag_lr`` applies to the embedding bag; zero leaves the bag frozen.
    ``warm_start``, when set, requires a validation split: it fits the head on
    the frozen projector first, starts the joint phase from those weights, and
    keeps the joint result only when its validation headline strictly beats the
    warm start.
    """

    train: TrainConfig
    projector_lr: float = DEFAULT_PROJECTOR_LR
    bag_lr: float = DEFAULT_BAG_LR
    warm_start: TrainConfig | None = None


def default_finetune_config(n_train: int, *, seed: int = 0) -> FinetuneConfig:
    """Two-phase warm-start + joint AdamW preset scaled to ``n_train`` rows.

    Pools of at least :data:`LARGE_FINETUNE_TRAIN_ROWS` train both the
    embedding bag and the dense tower at ``1e-4`` (joint head ``1e-3``).
    Smaller pools train both the embedding bag and the dense tower at ``1e-5``
    (joint head ``3e-4``). Both phases early-stop on validation loss, and the
    joint phase is kept only when its validation headline strictly beats the
    frozen-projector warm start.
    """
    if n_train < 1:
        raise ValueError(f"n_train must be positive, got {n_train}.")
    if n_train <= _SMALL_POOL_BATCH_CAP:
        batch_size = max(1, n_train // MIN_BATCHES_PER_EPOCH)
    elif n_train < LARGE_FINETUNE_TRAIN_ROWS:
        batch_size = min(
            _MEDIUM_POOL_BATCH_SIZE, max(1, n_train // MIN_BATCHES_PER_EPOCH)
        )
    else:
        batch_size = _LARGE_POOL_BATCH_SIZE

    if n_train >= LARGE_FINETUNE_TRAIN_ROWS:
        dense_lr, head_lr = 1e-4, 1e-3
    else:
        dense_lr, head_lr = 1e-5, 3e-4
    bag_lr = dense_lr

    return FinetuneConfig(
        train=TrainConfig(
            num_epochs=DEFAULT_FINETUNE_EPOCHS,
            optimizer_lr=head_lr,
            batch_size=batch_size,
            seed=seed,
            early_stopping_patience=DEFAULT_FINETUNE_PATIENCE,
        ),
        projector_lr=dense_lr,
        bag_lr=bag_lr,
        warm_start=TrainConfig(
            num_epochs=DEFAULT_FINETUNE_EPOCHS,
            optimizer_lr=DEFAULT_WARM_START_LR,
            batch_size=batch_size,
            seed=seed,
            early_stopping_patience=DEFAULT_FINETUNE_PATIENCE,
        ),
    )


@dataclass(frozen=True, kw_only=True)
class FinetuneResult(Generic[E]):
    """Probe metrics plus the embedder the head was trained with."""

    embedder: LuxicalEmbeddingModel
    evaluation: E

    @property
    def model(self) -> TwoLayerReLUNet:
        return self.evaluation.model

    def metrics_frame(self) -> pd.DataFrame:
        return self.evaluation.metrics_frame()


BinaryFinetuneResult = FinetuneResult[BinaryClassificationEvalResult]
MulticlassFinetuneResult = FinetuneResult[MulticlassClassificationEvalResult]
MultilabelFinetuneResult = FinetuneResult[MultilabelClassificationEvalResult]


@numba.njit(nogil=True)
def _gather_sharded_rows(
    offsets: NDArray[np.int64],
    indices: NDArray[np.int64],
    values: NDArray[np.float32],
    row_indices: NDArray[np.int64],
    num_shards: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]:
    """Copy each selected row's shard bags into one compact batch.

    ``shard_csr`` stores document ``row`` as bags
    ``[row * num_shards, (row + 1) * num_shards)``, and those bags occupy one
    contiguous span of ``indices``. A shuffled minibatch re-packs those spans
    and rewrites the per-shard offsets so the embedding bag still sees ``N``
    bags per document.
    """
    n_rows = row_indices.shape[0]
    total = 0
    for row_index in range(n_rows):
        bag_start = row_indices[row_index] * num_shards
        total += offsets[bag_start + num_shards] - offsets[bag_start]
    out_offsets = np.empty(n_rows * num_shards + 1, dtype=np.int64)
    out_indices = np.empty(total, dtype=np.int64)
    out_values = np.empty(total, dtype=np.float32)
    out_offsets[0] = 0
    cursor = 0
    bag_out = 0
    for row_index in range(n_rows):
        bag_start = row_indices[row_index] * num_shards
        start = offsets[bag_start]
        count = offsets[bag_start + num_shards] - start
        if count:
            out_indices[cursor : cursor + count] = indices[start : start + count]
            out_values[cursor : cursor + count] = values[start : start + count]
        row_cursor = cursor
        cursor += count
        for shard in range(num_shards):
            bag_out += 1
            out_offsets[bag_out] = row_cursor + (offsets[bag_start + shard + 1] - start)
    return out_offsets, out_indices, out_values


def cache_tfidf(
    embedder: LuxicalEmbeddingModel,
    texts: Sequence[str],
) -> ShardedCsrBatch:
    """Tokenize and shard ``texts`` once on CPU.

    The lexical featurizer does not depend on the weights being trained, so
    repeating it inside the epoch loop would not change the gradients.
    """
    if len(texts) == 0:
        raise ValueError("Cannot featurize an empty text split.")
    features = embedder.lexical_featurize(embedder.tokenize(texts))
    if features.layout != torch.sparse_csr:
        raise ValueError("Expected TF-IDF features as a sparse CSR tensor.")
    width = int(features.shape[1])
    if width != embedder.dense_projector.input_dim:
        raise ValueError(
            "TF-IDF width does not match the projector input dimension: "
            f"{width} != {embedder.dense_projector.input_dim}."
        )
    return embedder.shard_lexical_features(features)


def _require_cpu(projector: SparseToDenseNetwork) -> None:
    if projector.device.type != "cpu":
        raise ValueError(
            f"embeval fine-tuning runs on CPU only, got projector on {projector.device}."
        )


def _slice_tier(tier: TierCsrBatch, start: int, end: int) -> TierCsrBatch:
    bag_start = start * tier.num_shards
    bag_end = end * tier.num_shards
    base = int(tier.offsets[bag_start].item())
    stop = int(tier.offsets[bag_end].item())
    return TierCsrBatch(
        vocab_size=tier.vocab_size,
        num_shards=tier.num_shards,
        offsets=tier.offsets[bag_start : bag_end + 1] - base,
        indices=tier.indices[base:stop],
        values=tier.values[base:stop],
    )


def _slice_sharded(
    features: ShardedCsrBatch,
    start: int,
    end: int,
) -> ShardedCsrBatch:
    """View a contiguous document range. Shard bags for a row are adjacent."""
    return ShardedCsrBatch(
        batch_size=end - start,
        vocab_size=features.vocab_size,
        tiers=tuple(_slice_tier(tier, start, end) for tier in features.tiers),
    )


def _rows_tier(tier: TierCsrBatch, row_indices: NDArray[np.int64]) -> TierCsrBatch:
    out_offsets, out_indices, out_values = _gather_sharded_rows(
        np.ascontiguousarray(tier.offsets.numpy(), dtype=np.int64),
        np.ascontiguousarray(tier.indices.numpy(), dtype=np.int64),
        np.ascontiguousarray(tier.values.numpy(), dtype=np.float32),
        row_indices,
        tier.num_shards,
    )
    return TierCsrBatch(
        vocab_size=tier.vocab_size,
        num_shards=tier.num_shards,
        offsets=torch.from_numpy(out_offsets),
        indices=torch.from_numpy(out_indices),
        values=torch.from_numpy(out_values),
    )


def _rows_sharded(
    features: ShardedCsrBatch,
    row_indices: NDArray[np.int64],
) -> ShardedCsrBatch:
    if features.device.type != "cpu":
        raise ValueError("Cached TF-IDF batches must live on CPU.")
    contiguous_rows = np.ascontiguousarray(row_indices, dtype=np.int64)
    return ShardedCsrBatch(
        batch_size=int(contiguous_rows.shape[0]),
        vocab_size=features.vocab_size,
        tiers=tuple(_rows_tier(tier, contiguous_rows) for tier in features.tiers),
    )


@contextmanager
def _evaluating(*modules: nn.Module) -> Iterator[None]:
    was_training = [module.training for module in modules]
    try:
        for module in modules:
            module.eval()
        yield
    finally:
        for module, training in zip(modules, was_training, strict=True):
            module.train(training)


@torch.inference_mode()
def embed_cached_tfidf(
    embedder: LuxicalEmbeddingModel,
    features: ShardedCsrBatch,
    *,
    batch_size: int,
) -> NDArray[np.float32]:
    """Project cached sharded rows on CPU with the current projector weights."""
    if features.batch_size == 0:
        raise ValueError("Cannot embed an empty feature matrix.")
    _require_cpu(embedder.dense_projector)
    out = np.empty(
        (features.batch_size, embedder.dense_projector.output_dim),
        dtype=np.float32,
    )
    with _evaluating(embedder.dense_projector):
        for start in range(0, features.batch_size, batch_size):
            end = min(start + batch_size, features.batch_size)
            batch = _slice_sharded(features, start, end)
            embeddings = embedder.project_sparse_to_dense(batch)
            out[start:end] = embeddings.detach().numpy().astype(np.float32, copy=False)
    return out


def _snapshot_trainable(
    embedder: LuxicalEmbeddingModel,
    head: TwoLayerReLUNet,
) -> Snapshot:
    """Copy the projector and head weights so a later trial can restore them."""
    return (
        {
            key: value.detach().clone()
            for key, value in embedder.dense_projector.state_dict().items()
        },
        {key: value.detach().clone() for key, value in head.state_dict().items()},
    )


def _restore_trainable(
    embedder: LuxicalEmbeddingModel,
    head: TwoLayerReLUNet,
    snapshot: Snapshot,
) -> None:
    """Load a projector and head snapshot back into the live modules."""
    embedder.dense_projector.load_state_dict(snapshot[0])
    head.load_state_dict(snapshot[1])


def _mean_batch_loss(
    embedder: LuxicalEmbeddingModel,
    head: TwoLayerReLUNet,
    features: ShardedCsrBatch,
    y: Labels,
    batch_size: int,
    batch_loss: BatchLoss,
) -> float:
    """Global mean of ``batch_loss``, weighted by the number of target elements."""
    total = 0.0
    weight = 0
    n_rows = int(y.shape[0])
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        targets = torch.from_numpy(np.ascontiguousarray(y[start:end]))
        logits = head(
            embedder.project_sparse_to_dense(_slice_sharded(features, start, end))
        )
        element_count = int(targets.numel())
        total += batch_loss(logits, targets).item() * element_count
        weight += element_count
    if weight == 0:
        raise ValueError("Validation split has no rows.")
    return total / weight


@contextmanager
def _configured_adamw(
    projector: SparseToDenseNetwork,
    head: TwoLayerReLUNet,
    config: FinetuneConfig,
) -> Iterator[torch.optim.AdamW]:
    """Tied-beta AdamW with separate bag, dense-tower, and head rates.

    A zero learning rate leaves that group out of the optimizer. Frozen
    parameters are restored to ``requires_grad`` on the way out, including
    when training raises.
    """
    groups: list[dict[str, Any]] = []
    frozen: list[nn.Parameter] = []

    def assign(params: Iterator[nn.Parameter], learning_rate: float) -> None:
        param_list = list(params)
        if learning_rate > 0 and param_list:
            groups.append({"params": param_list, "lr": learning_rate})
            for param in param_list:
                param.requires_grad_(True)
        else:
            frozen.extend(param_list)
            for param in param_list:
                param.requires_grad_(False)

    assign(projector.embedding_bag.parameters(), config.bag_lr)
    assign(projector.dense_layers.parameters(), config.projector_lr)
    assign(head.parameters(), config.train.optimizer_lr)
    try:
        if not groups:
            raise ValueError("At least one learning rate must be positive.")
        yield torch.optim.AdamW(
            groups,
            betas=(config.train.optimizer_beta, config.train.optimizer_beta),
            eps=ADAM_EPS,
            weight_decay=config.train.optimizer_weight_decay,
        )
    finally:
        for param in frozen:
            param.requires_grad_(True)


def _train_joint(
    config: FinetuneConfig,
    embedder: LuxicalEmbeddingModel,
    head: TwoLayerReLUNet,
    features: ShardedCsrBatch,
    y: Labels,
    batch_loss: BatchLoss,
    features_val: ShardedCsrBatch | None = None,
    y_val: Labels | None = None,
) -> TrainResult:
    """Train the projector and head in place on CPU. Cached bags stay fixed."""
    train = config.train
    patience = train.early_stopping_patience
    if patience is not None and (features_val is None or y_val is None):
        raise ValueError("early_stopping_patience requires a validation split.")
    if int(y.shape[0]) != features.batch_size:
        raise ValueError(
            f"Training split has {features.batch_size} feature rows "
            f"but {y.shape[0]} labels."
        )
    if (
        features_val is not None
        and y_val is not None
        and int(y_val.shape[0]) != features_val.batch_size
    ):
        raise ValueError(
            f"Validation split has {features_val.batch_size} feature rows "
            f"but {y_val.shape[0]} labels."
        )

    projector = embedder.dense_projector
    _require_cpu(projector)
    logger.info(
        "Joint AdamW bag_lr=%g dense_lr=%g head_lr=%g beta=%g",
        config.bag_lr,
        config.projector_lr,
        train.optimizer_lr,
        train.optimizer_beta,
    )
    rng = np.random.default_rng(train.seed)
    best_state: Snapshot | None = None
    best_val_loss = float("inf")
    best_epoch: int | None = None
    epochs_without_improvement = 0
    epochs_trained = 0
    val_losses: list[float] = []
    early_stopping: EarlyStoppingResult | None = None
    n_rows = features.batch_size
    with (
        _configured_adamw(projector, head, config) as optimizer,
        logging_redirect_tqdm(),
    ):
        for epoch in tqdm(range(train.num_epochs), desc="Training", unit="epoch"):
            projector.train()
            head.train()
            batch_losses: list[float] = []
            permutation = rng.permutation(n_rows)
            for stop in range(train.batch_size, n_rows + 1, train.batch_size):
                rows = permutation[stop - train.batch_size : stop]
                targets = torch.from_numpy(np.ascontiguousarray(y[rows]))
                optimizer.zero_grad()
                loss = batch_loss(
                    head(
                        embedder.project_sparse_to_dense(_rows_sharded(features, rows))
                    ),
                    targets,
                )
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
            if not batch_losses:
                raise ValueError(
                    "Training produced zero optimizer steps. "
                    "Increase n_train or lower batch_size."
                )
            epoch_loss = float(np.mean(batch_losses))
            epochs_trained = epoch + 1
            if patience is None:
                logger.info(
                    f"Epoch {epoch + 1}/{train.num_epochs}, loss: {epoch_loss:.4f}"
                )
                continue

            assert features_val is not None and y_val is not None
            with _evaluating(projector, head), torch.inference_mode():
                val_loss = _mean_batch_loss(
                    embedder,
                    head,
                    features_val,
                    y_val,
                    train.batch_size,
                    batch_loss,
                )
            if not np.isfinite(val_loss):
                raise ValueError(f"Validation loss is not finite at epoch {epoch + 1}.")
            val_losses.append(val_loss)
            logger.info(
                f"Epoch {epoch + 1}/{train.num_epochs}, "
                f"loss: {epoch_loss:.4f}, val_loss: {val_loss:.4f}"
            )
            # A tie keeps the earlier checkpoint: only a strict decrease counts.
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = _snapshot_trainable(embedder, head)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    assert best_epoch is not None
                    logger.info(
                        f"Early stopping at epoch {epoch + 1}. "
                        f"Best epoch is {best_epoch + 1} "
                        f"with val loss {best_val_loss:.4f}."
                    )
                    break

        if patience is not None:
            if best_state is None or best_epoch is None:
                raise ValueError("Early stopping was enabled but no epoch was trained.")
            _restore_trainable(embedder, head, best_state)
            early_stopping = EarlyStoppingResult(
                best_epoch=best_epoch,
                best_val_loss=best_val_loss,
                val_losses=tuple(val_losses),
            )
        projector.train()
        head.train()
    return TrainResult(epochs_trained=epochs_trained, early_stopping=early_stopping)


def _check_split_pair(
    texts: Sequence[str] | None,
    labels: Labels | Sequence[object] | None,
    split_name: str,
) -> None:
    if (texts is None) != (labels is None):
        raise ValueError(f"{split_name} texts and labels must be provided together.")
    if texts is not None and labels is not None and len(texts) != len(labels):
        raise ValueError(
            f"{split_name} has {len(texts)} texts but {len(labels)} label rows."
        )


def _finetune(
    *,
    embedder: LuxicalEmbeddingModel,
    config: FinetuneConfig,
    model_config: TwoLayerReLUNetConfig | None,
    output_dim: int,
    train_texts: Sequence[str],
    y_train: Labels,
    test_texts: Sequence[str],
    y_test: Labels,
    validation_texts: Sequence[str] | None,
    y_val: Labels | None,
    batch_loss: BatchLoss,
    validation_loss: ValidationLoss,
    metric_name: str,
    validation_score: Callable[[TwoLayerReLUNet, NDArray[np.float32], Labels], float],
    build_eval: Callable[
        [
            TwoLayerReLUNet,
            TrainResult,
            NDArray[np.float32],
            NDArray[np.float32] | None,
            NDArray[np.float32],
        ],
        E,
    ],
) -> FinetuneResult[E]:
    """Cache splits, optionally warm-start the head, then train jointly on CPU.

    The joint run is discarded when its validation headline does not strictly
    beat the warm start.
    """
    _require_cpu(embedder.dense_projector)
    if config.warm_start is not None and (validation_texts is None or y_val is None):
        raise ValueError("warm_start requires a validation split.")

    train_features = cache_tfidf(embedder, train_texts)
    test_features = cache_tfidf(embedder, test_texts)
    validation_features = (
        None if validation_texts is None else cache_tfidf(embedder, validation_texts)
    )

    default_head_seed = (
        config.warm_start.seed if config.warm_start is not None else config.train.seed
    )
    head = build_two_layer_relu(
        model_config,
        input_dim=embedder.dense_projector.output_dim,
        output_dim=output_dim,
        default_init_seed=default_head_seed,
    )

    # Optional phase 1: fit the head on frozen embeddings and record its validation score.
    warm_snapshot: Snapshot | None = None
    warm_result: TrainResult | None = None
    warm_headline: float | None = None
    if config.warm_start is not None:
        assert validation_features is not None and y_val is not None
        x_warm_train = embed_cached_tfidf(
            embedder, train_features, batch_size=config.warm_start.batch_size
        )
        x_warm_val = embed_cached_tfidf(
            embedder, validation_features, batch_size=config.warm_start.batch_size
        )
        warm_result = train_head(
            config=config.warm_start,
            model=head,
            X=x_warm_train,
            y=y_train,
            batch_loss=batch_loss,
            X_val=x_warm_val,
            y_val=y_val,
            validation_loss=validation_loss,
        )
        warm_snapshot = _snapshot_trainable(embedder, head)
        warm_headline = validation_score(head, x_warm_val, y_val)

    # Phase 2: joint projector + head training, reverting if validation regresses.
    kept = _train_joint(
        config,
        embedder,
        head,
        train_features,
        y_train,
        batch_loss,
        validation_features,
        y_val,
    )
    batch_size = config.train.batch_size
    x_val: NDArray[np.float32] | None = None
    if (
        warm_headline is not None
        and warm_snapshot is not None
        and warm_result is not None
        and validation_features is not None
        and y_val is not None
    ):
        x_val = embed_cached_tfidf(embedder, validation_features, batch_size=batch_size)
        joint_headline = validation_score(head, x_val, y_val)
        if joint_headline <= warm_headline:
            logger.info(
                "Joint validation %s %.4f did not beat the warm start %.4f.",
                metric_name,
                joint_headline,
                warm_headline,
            )
            _restore_trainable(embedder, head, warm_snapshot)
            kept = warm_result
            x_val = None

    x_train = embed_cached_tfidf(embedder, train_features, batch_size=batch_size)
    x_test = embed_cached_tfidf(embedder, test_features, batch_size=batch_size)
    if validation_features is not None and x_val is None:
        x_val = embed_cached_tfidf(embedder, validation_features, batch_size=batch_size)
    return FinetuneResult(
        embedder=embedder,
        evaluation=build_eval(head, kept, x_train, x_val, x_test),
    )


def finetune_binary_classification(
    *,
    embedder: LuxicalEmbeddingModel,
    train_texts: Sequence[str],
    train_labels: NDArray[np.float32],
    test_texts: Sequence[str],
    test_labels: NDArray[np.float32],
    validation_texts: Sequence[str] | None = None,
    validation_labels: NDArray[np.float32] | None = None,
    config: FinetuneConfig | None = None,
    model_config: TwoLayerReLUNetConfig | None = None,
) -> BinaryFinetuneResult:
    """Train Luxical and a binary ReLU head. Metrics match the frozen probe."""
    _check_split_pair(train_texts, train_labels, "Train")
    _check_split_pair(test_texts, test_labels, "Test")
    _check_split_pair(validation_texts, validation_labels, "Validation")
    y_train = np.asarray(train_labels, dtype=np.float32)
    y_test = np.asarray(test_labels, dtype=np.float32)
    y_val = (
        None
        if validation_labels is None
        else np.asarray(validation_labels, dtype=np.float32)
    )

    def validation_score(
        head: TwoLayerReLUNet,
        embeddings: NDArray[np.float32],
        labels: Labels,
    ) -> float:
        probabilities = predict_binary(head, embeddings)
        truth = (np.asarray(labels) > 0.5).astype(np.int32)
        return float(binary_classification_gini(truth, probabilities))

    def build_eval(
        head: TwoLayerReLUNet,
        result: TrainResult,
        x_train: NDArray[np.float32],
        x_val: NDArray[np.float32] | None,
        x_test: NDArray[np.float32],
    ) -> BinaryClassificationEvalResult:
        y_train_pred = predict_binary(head, x_train)
        y_test_pred = predict_binary(head, x_test)
        y_train_binary = (y_train > 0.5).astype(np.int32)
        y_test_binary = (y_test > 0.5).astype(np.int32)
        y_val_pred = None if x_val is None else predict_binary(head, x_val)
        y_val_binary = None if y_val is None else (y_val > 0.5).astype(np.int32)
        gini_score_validation = None
        n_validation = None
        if y_val is not None and y_val_pred is not None and y_val_binary is not None:
            gini_score_validation = float(
                binary_classification_gini(y_val_binary, y_val_pred)
            )
            n_validation = int(y_val.shape[0])
        return BinaryClassificationEvalResult(
            gini_score_train=float(
                binary_classification_gini(y_train_binary, y_train_pred)
            ),
            gini_score_test=float(
                binary_classification_gini(y_test_binary, y_test_pred)
            ),
            n_train=int(y_train.shape[0]),
            n_test=int(y_test.shape[0]),
            model=head,
            y_train_pred=y_train_pred,
            y_test_pred=y_test_pred,
            y_train_binary=y_train_binary,
            y_test_binary=y_test_binary,
            epochs_trained=result.epochs_trained,
            gini_score_validation=gini_score_validation,
            n_validation=n_validation,
            y_val_pred=y_val_pred,
            y_val_binary=y_val_binary,
            early_stopping=result.early_stopping,
        )

    return _finetune(
        embedder=embedder,
        config=config
        or (
            FinetuneConfig(train=DEFAULT_BINARY_TRAIN_CONFIG)
            if y_val is None
            else default_finetune_config(int(y_train.shape[0]))
        ),
        model_config=model_config,
        output_dim=1,
        train_texts=train_texts,
        y_train=y_train,
        test_texts=test_texts,
        y_test=y_test,
        validation_texts=validation_texts,
        y_val=y_val,
        batch_loss=_binary_batch_loss,
        validation_loss=_binary_validation_loss,
        metric_name="Gini",
        validation_score=validation_score,
        build_eval=build_eval,
    )


def finetune_multiclass_classification(
    *,
    embedder: LuxicalEmbeddingModel,
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    validation_texts: Sequence[str],
    validation_labels: Sequence[str],
    test_texts: Sequence[str],
    test_labels: Sequence[str],
    config: FinetuneConfig | None = None,
    model_config: TwoLayerReLUNetConfig | None = None,
) -> MulticlassFinetuneResult:
    """Train Luxical and a multiclass ReLU head. Metrics match the frozen probe."""
    _check_split_pair(train_texts, train_labels, "Train")
    _check_split_pair(validation_texts, validation_labels, "Validation")
    _check_split_pair(test_texts, test_labels, "Test")
    label_names = tuple(sorted(set(train_labels)))
    if len(label_names) < MIN_CLASSES:
        raise ValueError(
            "Multiclass training labels must include at least two classes, "
            f"but found {len(label_names)}."
        )
    y_train = encode_labels(list(train_labels), label_names, "train")
    y_validation = encode_labels(list(validation_labels), label_names, "validation")
    y_test = encode_labels(list(test_labels), label_names, "test")
    n_classes = len(label_names)

    def validation_score(
        head: TwoLayerReLUNet,
        embeddings: NDArray[np.float32],
        labels: Labels,
    ) -> float:
        return multiclass_scores(
            np.asarray(labels, dtype=np.int64),
            predict_multiclass(head, embeddings),
            n_classes,
        )[0]

    def build_eval(
        head: TwoLayerReLUNet,
        result: TrainResult,
        x_train: NDArray[np.float32],
        x_val: NDArray[np.float32] | None,
        x_test: NDArray[np.float32],
    ) -> MulticlassClassificationEvalResult:
        if x_val is None:
            raise ValueError("Multiclass scoring requires a validation split.")
        y_train_pred = predict_multiclass(head, x_train)
        y_validation_pred = predict_multiclass(head, x_val)
        y_test_pred = predict_multiclass(head, x_test)
        macro_f1_train, accuracy_train = multiclass_scores(
            y_train, y_train_pred, n_classes
        )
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
            n_train=int(y_train.shape[0]),
            n_validation=int(y_validation.shape[0]),
            n_test=int(y_test.shape[0]),
            n_classes=n_classes,
            epochs_trained=result.epochs_trained,
            early_stopping=result.early_stopping,
            label_names=label_names,
            model=head,
            y_train=y_train,
            y_validation=y_validation,
            y_test=y_test,
            y_train_pred=y_train_pred,
            y_validation_pred=y_validation_pred,
            y_test_pred=y_test_pred,
        )

    return _finetune(
        embedder=embedder,
        config=config or default_finetune_config(int(y_train.shape[0])),
        model_config=model_config,
        output_dim=n_classes,
        train_texts=train_texts,
        y_train=y_train,
        test_texts=test_texts,
        y_test=y_test,
        validation_texts=validation_texts,
        y_val=y_validation,
        batch_loss=_batch_cross_entropy,
        validation_loss=_mean_cross_entropy_loss,
        metric_name="macro F1",
        validation_score=validation_score,
        build_eval=build_eval,
    )


def finetune_multilabel_classification(
    *,
    embedder: LuxicalEmbeddingModel,
    train_texts: Sequence[str],
    train_labels: Sequence[Sequence[str]],
    validation_texts: Sequence[str],
    validation_labels: Sequence[Sequence[str]],
    test_texts: Sequence[str],
    test_labels: Sequence[Sequence[str]],
    config: FinetuneConfig | None = None,
    model_config: TwoLayerReLUNetConfig | None = None,
) -> MultilabelFinetuneResult:
    """Train Luxical and a multilabel ReLU head. Metrics match the frozen probe."""
    _check_split_pair(train_texts, train_labels, "Train")
    _check_split_pair(validation_texts, validation_labels, "Validation")
    _check_split_pair(test_texts, test_labels, "Test")
    train_rows = [list(row) for row in train_labels]
    validation_rows = [list(row) for row in validation_labels]
    test_rows = [list(row) for row in test_labels]
    label_names = tuple(sorted({label for row in train_rows for label in row}))
    if len(label_names) < 1:
        raise ValueError("Training labels must include at least one label.")
    y_train = encode_label_lists(train_rows, label_names, "train")
    y_validation = encode_label_lists(validation_rows, label_names, "validation")
    y_test = encode_label_lists(test_rows, label_names, "test")

    def validation_score(
        head: TwoLayerReLUNet,
        embeddings: NDArray[np.float32],
        labels: Labels,
    ) -> float:
        probabilities = predict_multilabel(head, embeddings)
        truth = np.asarray(labels, dtype=np.float32)
        return _score_split(
            truth,
            probabilities,
            choose_decision_threshold(truth, probabilities),
        )[0]

    def build_eval(
        head: TwoLayerReLUNet,
        result: TrainResult,
        x_train: NDArray[np.float32],
        x_val: NDArray[np.float32] | None,
        x_test: NDArray[np.float32],
    ) -> MultilabelClassificationEvalResult:
        if x_val is None:
            raise ValueError("Multilabel scoring requires a validation split.")
        y_train_pred = predict_multilabel(head, x_train)
        y_validation_pred = predict_multilabel(head, x_val)
        y_test_pred = predict_multilabel(head, x_test)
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
            n_train=int(y_train.shape[0]),
            n_validation=int(y_validation.shape[0]),
            n_test=int(y_test.shape[0]),
            n_labels=len(label_names),
            epochs_trained=result.epochs_trained,
            early_stopping=result.early_stopping,
            label_names=label_names,
            model=head,
            y_train=y_train,
            y_validation=y_validation,
            y_test=y_test,
            y_train_pred=y_train_pred,
            y_validation_pred=y_validation_pred,
            y_test_pred=y_test_pred,
        )

    return _finetune(
        embedder=embedder,
        config=config or default_finetune_config(int(y_train.shape[0])),
        model_config=model_config,
        output_dim=len(label_names),
        train_texts=train_texts,
        y_train=y_train,
        test_texts=test_texts,
        y_test=y_test,
        validation_texts=validation_texts,
        y_val=y_validation,
        batch_loss=_multilabel_batch_loss,
        validation_loss=_multilabel_validation_loss,
        metric_name="micro F1",
        validation_score=validation_score,
        build_eval=build_eval,
    )


def save_finetuned_checkpoint(
    embedder: LuxicalEmbeddingModel,
    head: TwoLayerReLUNet,
    path: str | Path,
    *,
    label_names: tuple[str, ...] | None = None,
) -> None:
    """Write the embedder with ``save_model`` and the ReLU head as ``head.pt``."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    save_model(embedder, directory)
    torch.save(
        {
            "state_dict": {
                key: value.detach().cpu() for key, value in head.state_dict().items()
            },
            "config": head.config.model_dump(),
            "label_names": None if label_names is None else list(label_names),
        },
        directory / HEAD_CHECKPOINT_FILENAME,
    )


def _supervised_table(path: str | Path, kind: str) -> tuple[str, pa.Table]:
    location = parquet_fspath(path)
    schema = read_parquet_schema(location)
    validate_string_column_schema(schema, location, _TEXT_COLUMN)
    if kind == "binary":
        validate_numeric_column_schema(schema, location, _TARGET_COLUMN)
    elif kind == "multiclass":
        validate_string_column_schema(schema, location, _TARGET_COLUMN)
    else:
        validate_string_list_column_schema(schema, location, _TARGET_COLUMN)
    table = pq.read_table(location, columns=[_TEXT_COLUMN, _TARGET_COLUMN])
    if table.column(_TEXT_COLUMN).null_count > 0:
        raise ValueError(f"{location} text column cannot contain null values.")
    if table.column(_TARGET_COLUMN).null_count > 0:
        raise ValueError(f"{location} target column cannot contain null values.")
    return location, table


def load_binary_text_parquet(
    path: str | Path,
) -> tuple[list[str], NDArray[np.float32]]:
    """Load ``text`` and binary ``target`` from a supervised parquet."""
    location, table = _supervised_table(path, "binary")
    texts: list[str] = table.column(_TEXT_COLUMN).to_pylist()
    labels = np.asarray(
        table.column(_TARGET_COLUMN).combine_chunks().to_numpy(zero_copy_only=False),
        dtype=np.float32,
    ).copy()
    if not np.isfinite(labels).all():
        raise ValueError(f"{location} target column must contain only finite values.")
    if not np.all(np.isin(np.unique(labels), [0.0, 1.0])):
        raise ValueError(f"{location} target column must be binary (0/1 or bool).")
    return texts, labels


def load_multiclass_text_parquet(path: str | Path) -> tuple[list[str], list[str]]:
    """Load ``text`` and string ``target`` from a supervised parquet."""
    location, table = _supervised_table(path, "multiclass")
    texts: list[str] = table.column(_TEXT_COLUMN).to_pylist()
    labels: list[str] = table.column(_TARGET_COLUMN).to_pylist()
    blank = next((index for index, label in enumerate(labels) if label == ""), None)
    if blank is not None:
        raise ValueError(
            f"{location} target column must contain non-empty strings (row {blank})."
        )
    return texts, labels


def load_multilabel_text_parquet(
    path: str | Path,
) -> tuple[list[str], list[list[str]]]:
    """Load ``text`` and list ``target`` from a supervised parquet."""
    location, table = _supervised_table(path, "multilabel")
    texts: list[str] = table.column(_TEXT_COLUMN).to_pylist()
    target = table.column(_TARGET_COLUMN).combine_chunks()
    if target.values.null_count > 0:
        raise ValueError(f"{location} target column must contain lists of strings.")
    rows: list[list[str]] = target.to_pylist()
    blank = next(
        (index for index, row in enumerate(rows) if any(label == "" for label in row)),
        None,
    )
    if blank is not None:
        raise ValueError(
            f"{location} target column must contain non-empty strings (row {blank})."
        )
    return texts, rows
