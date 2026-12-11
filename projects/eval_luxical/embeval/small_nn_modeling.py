"""Shared two-layer ReLU model for small neural-net modeling.

Each task supplies the loss and how outputs become predictions. The network,
the training loop, and early stopping are shared.
Early stopping stays off unless ``TrainConfig.early_stopping_patience`` is set,
even when a validation split is passed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from pydantic import BaseModel
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

logger = logging.getLogger(__name__)

BatchLoss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
ValidationLoss = Callable[
    [nn.Module, NDArray[np.float32], NDArray[np.float32] | NDArray[np.int64], int],
    float,
]


class TwoLayerReLUNetConfig(BaseModel):
    input_dim: int
    hidden_dim: int = 384
    output_dim: int = 1
    init_seed: int = 0


class TwoLayerReLUNet(nn.Module):
    def __init__(self, config: TwoLayerReLUNetConfig) -> None:
        self.config: TwoLayerReLUNetConfig = config
        super().__init__()
        rng = torch.Generator(device="cpu").manual_seed(config.init_seed)
        self.layer1: nn.Linear = nn.Linear(
            self.config.input_dim, self.config.hidden_dim, bias=False
        )
        self.layer2: nn.Linear = nn.Linear(
            self.config.hidden_dim, self.config.hidden_dim, bias=False
        )
        self.layer3: nn.Linear = nn.Linear(
            self.config.hidden_dim, self.config.output_dim, bias=True
        )
        nn.init.xavier_normal_(self.layer1.weight, generator=rng)
        nn.init.xavier_normal_(self.layer2.weight, generator=rng)
        nn.init.xavier_normal_(self.layer3.weight, generator=rng)
        nn.init.zeros_(self.layer3.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        return x


def require_matching_embedding_dim(
    X_train: NDArray[np.float32],
    splits: dict[str, NDArray[np.float32]],
) -> int:
    """Return the training embedding width, or raise if a split differs."""
    train_dim = int(X_train.shape[1])
    for split_name, features in splits.items():
        split_dim = int(features.shape[1])
        if split_dim != train_dim:
            raise ValueError(
                f"Train and {split_name} embedding dimensions must match, but got "
                f"{train_dim} and {split_dim}."
            )
    return train_dim


def build_two_layer_relu(
    model_config: TwoLayerReLUNetConfig | None,
    *,
    input_dim: int,
    output_dim: int,
    default_init_seed: int = 0,
) -> TwoLayerReLUNet:
    """Build the shared network for this task's input and output width."""
    if model_config is None:
        model_config = TwoLayerReLUNetConfig(
            input_dim=input_dim,
            output_dim=output_dim,
            init_seed=default_init_seed,
        )
    elif model_config.input_dim != input_dim:
        raise ValueError(
            "model_config.input_dim does not match the embedding dimension: "
            f"{model_config.input_dim} != {input_dim}."
        )
    elif model_config.output_dim != output_dim:
        raise ValueError(
            "model_config.output_dim does not match this task: "
            f"{model_config.output_dim} != {output_dim}."
        )
    return TwoLayerReLUNet(model_config)


@dataclass(frozen=True, kw_only=True)
class TrainConfig:
    """AdamW settings for a model trained on frozen embeddings.

    ``early_stopping_patience`` is off by default. Passing a validation split
    to :func:`train` does not turn it on. Set it to the number of epochs
    without a strictly lower validation loss to run before stopping. Training
    then restores that checkpoint, and a validation split is required.
    """

    num_epochs: int
    optimizer_lr: float = 5e-3
    optimizer_beta: float = 0.9
    optimizer_weight_decay: float = 0.0
    batch_size: int = 4096
    seed: int = 0
    early_stopping_patience: int | None = None

    def __post_init__(self) -> None:
        if self.num_epochs < 1:
            raise ValueError("num_epochs must be a positive integer.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if (
            self.early_stopping_patience is not None
            and self.early_stopping_patience < 1
        ):
            raise ValueError("early_stopping_patience must be a positive integer.")


DEFAULT_BINARY_TRAIN_CONFIG = TrainConfig(
    num_epochs=2, optimizer_lr=1e-2, batch_size=4096
)
DEFAULT_SUPERVISED_TRAIN_CONFIG = TrainConfig(
    num_epochs=20, optimizer_lr=1e-2, batch_size=4096
)
# Require at least this many full batches per epoch so drop_last=True does not
# silently discard >25% of training data or leave zero optimizer steps.
MIN_BATCHES_PER_EPOCH = 4


@dataclass(frozen=True, kw_only=True)
class EarlyStoppingResult:
    """The checkpoint selected from validation loss.

    ``TrainResult.early_stopping`` stays ``None`` unless
    ``TrainConfig.early_stopping_patience`` is set. When this object is
    present, every field is populated.
    """

    best_epoch: int
    best_val_loss: float
    val_losses: tuple[float, ...]


@dataclass(frozen=True, kw_only=True)
class TrainResult:
    """How far training ran, and the checkpoint kept when early stopping is on."""

    epochs_trained: int
    early_stopping: EarlyStoppingResult | None = None


class DataloadEpoch:
    """One shuffled pass over ``X`` and ``y`` in fixed-size batches.

    Labels keep their dtype, so callers pass float targets for BCE or MSE and
    integer class indices for cross-entropy.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        X: NDArray[np.float32],
        y: NDArray[np.float32] | NDArray[np.int64],
        batch_size: int,
        drop_last: bool = True,
    ):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.indices = rng.permutation(X.shape[0])
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.i = 0

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        return self

    def __len__(self) -> int:
        n, remainder = divmod(len(self.indices), self.batch_size)
        return n + (1 if remainder > 0 and not self.drop_last else 0)

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.i * self.batch_size
        end = start + self.batch_size
        if start >= len(self.indices) or (end > len(self.indices) and self.drop_last):
            raise StopIteration
        idx = self.indices[start:end]
        self.i += 1
        return self.X[idx], self.y[idx]


def train(
    config: TrainConfig,
    model: nn.Module,
    X: NDArray[np.float32],
    y: NDArray[np.float32] | NDArray[np.int64],
    batch_loss: BatchLoss,
    X_val: NDArray[np.float32] | None = None,
    y_val: NDArray[np.float32] | NDArray[np.int64] | None = None,
    validation_loss: ValidationLoss | None = None,
) -> TrainResult:
    """Train ``model`` in place for ``config.num_epochs`` and keep the final weights.

    ``batch_loss`` maps a batch of logits and targets to a scalar loss.
    ``validation_loss`` maps the model and a full split to a mean loss. When
    ``config.early_stopping_patience`` is set, both the validation arrays and
    ``validation_loss`` are required. Training then restores the weights with
    the lowest validation loss and stops after that many epochs without a
    strictly lower loss. ``best_epoch`` is 0-based. This function does not
    return predictions.
    """
    patience = config.early_stopping_patience
    if patience is not None and (
        X_val is None or y_val is None or validation_loss is None
    ):
        raise ValueError("early_stopping_patience requires a validation split.")

    n_train = int(X.shape[0])
    if n_train < config.batch_size * MIN_BATCHES_PER_EPOCH:
        raise ValueError(
            f"batch_size={config.batch_size} is too large for n_train={n_train}: "
            f"need at least {MIN_BATCHES_PER_EPOCH} full batches per epoch "
            f"(max batch_size={n_train // MIN_BATCHES_PER_EPOCH}). "
            "Lower TrainConfig.batch_size or increase n_train."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer_lr,
        betas=(config.optimizer_beta, config.optimizer_beta),
        weight_decay=config.optimizer_weight_decay,
    )
    rng = np.random.default_rng(config.seed)
    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    best_epoch: int | None = None
    epochs_without_improvement = 0
    epochs_trained = 0
    val_losses: list[float] = []
    with logging_redirect_tqdm():
        for epoch in tqdm(range(config.num_epochs), desc="Training", unit="epoch"):
            model.train()
            batch_losses: list[float] = []
            for X_batch, y_batch in DataloadEpoch(
                rng=rng, X=X, y=y, batch_size=config.batch_size
            ):
                optimizer.zero_grad()
                loss = batch_loss(model(X_batch), y_batch)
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
                    f"Epoch {epoch + 1}/{config.num_epochs}, loss: {epoch_loss:.4f}"
                )
                continue

            assert (
                X_val is not None and y_val is not None and validation_loss is not None
            )
            model.eval()
            val_loss = validation_loss(model, X_val, y_val, config.batch_size)
            if not np.isfinite(val_loss):
                raise ValueError(f"Validation loss is not finite at epoch {epoch + 1}.")
            val_losses.append(val_loss)
            logger.info(
                f"Epoch {epoch + 1}/{config.num_epochs}, "
                f"loss: {epoch_loss:.4f}, val_loss: {val_loss:.4f}"
            )
            # A tie keeps the earlier checkpoint: only a strict decrease counts.
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                # Later epochs must not mutate the checkpoint we may restore.
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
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

    early_stopping: EarlyStoppingResult | None = None
    if patience is not None:
        if best_state is None or best_epoch is None:
            raise ValueError("Early stopping was enabled but no epoch was trained.")
        model.load_state_dict(best_state)
        early_stopping = EarlyStoppingResult(
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            val_losses=tuple(val_losses),
        )
    model.train()
    return TrainResult(epochs_trained=epochs_trained, early_stopping=early_stopping)
