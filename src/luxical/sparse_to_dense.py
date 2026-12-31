"""Sparse-to-dense neural projection for TF-IDF document vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from luxical._native import shard_csr_tiers
from luxical.misc_utils import l2_normalize

if TYPE_CHECKING:
    from luxical._native import ShardedCsrTuple


@dataclass(frozen=True)
class EmbeddingTierSpec:
    """One contiguous frequency tier (ordered most-frequent tier ``0`` to rarest ``T - 1``).

    Because ``vocabulary_ngrams`` is stored in ascending frequency order (column
    ``V - 1`` is most frequent), tier ``0`` maps to CSR columns ``[V - v_0, V)``,
    tier ``1`` to ``[V - v_0 - v_1, V - v_0)``, and tier ``T - 1`` to ``[0, v_{T-1})``.
    An un-tiered model is simply a single tier ``(EmbeddingTierSpec(V, d, num_shards),)``.
    """

    vocab_size: int
    embedding_dim: int
    num_shards: int = 1

    def __post_init__(self) -> None:
        if self.vocab_size < 1 or self.embedding_dim < 1 or self.num_shards < 1:
            raise ValueError("EmbeddingTierSpec dimensions must all be >= 1.")

    @property
    def output_dim(self) -> int:
        return self.num_shards * self.embedding_dim


def tier_index_ranges(
    embedding_tiers: Sequence[EmbeddingTierSpec],
) -> tuple[tuple[int, int], ...]:
    """Return half-open global CSR column intervals ``(low_t, high_t)`` per tier."""
    if not embedding_tiers:
        raise ValueError("embedding_tiers must contain at least one tier.")
    cursor = sum(tier.vocab_size for tier in embedding_tiers)
    ranges: list[tuple[int, int]] = []
    for tier in embedding_tiers:
        ranges.append((cursor - tier.vocab_size, cursor))
        cursor -= tier.vocab_size
    return tuple(ranges)


@dataclass(frozen=True)
class TierCsrBatch:
    """Flat 1D ``EmbeddingBag`` inputs for one frequency tier (``batch_size * num_shards`` bags)."""

    vocab_size: int
    num_shards: int
    offsets: torch.Tensor
    indices: torch.Tensor
    values: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.values.device

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> TierCsrBatch:
        target = torch.device(device)
        if self.device == target:
            return self
        return TierCsrBatch(
            vocab_size=self.vocab_size,
            num_shards=self.num_shards,
            offsets=self.offsets.to(device=target, non_blocking=non_blocking),
            indices=self.indices.to(device=target, non_blocking=non_blocking),
            values=self.values.to(device=target, non_blocking=non_blocking),
        )

    def pin_memory(self) -> TierCsrBatch:
        return TierCsrBatch(
            vocab_size=self.vocab_size,
            num_shards=self.num_shards,
            offsets=self.offsets.pin_memory(),
            indices=self.indices.pin_memory(),
            values=self.values.pin_memory(),
        )


@dataclass(frozen=True)
class ShardedCsrBatch:
    """Sharded ``EmbeddingBag`` inputs across ``T >= 1`` tiers for ``batch_size`` documents.

    Un-tiered models use ``len(tiers) == 1``; multi-tier models store one
    :class:`TierCsrBatch` per tier in ``tiers`` with tier-local indices in
    ``[0, tier.vocab_size)``.
    """

    batch_size: int
    vocab_size: int
    tiers: tuple[TierCsrBatch, ...]

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError("ShardedCsrBatch requires at least one TierCsrBatch.")

    @property
    def device(self) -> torch.device:
        return self.tiers[0].device

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> ShardedCsrBatch:
        target = torch.device(device)
        if self.device == target:
            return self
        return ShardedCsrBatch(
            batch_size=self.batch_size,
            vocab_size=self.vocab_size,
            tiers=tuple(
                tier.to(target, non_blocking=non_blocking) for tier in self.tiers
            ),
        )

    def pin_memory(self) -> ShardedCsrBatch:
        return ShardedCsrBatch(
            batch_size=self.batch_size,
            vocab_size=self.vocab_size,
            tiers=tuple(tier.pin_memory() for tier in self.tiers),
        )


def sharded_csr_batch_from_native(
    native_out: ShardedCsrTuple,
    tiers: Sequence[EmbeddingTierSpec],
    *,
    batch_size: int,
    vocab_size: int,
    is_uniform_shorthand: bool = False,
) -> ShardedCsrBatch:
    """Wrap packed Rust sharded CSR arrays into zero-copy :class:`ShardedCsrBatch` views."""
    flat_idx, flat_val, flat_off, tier_nnz_starts, tier_offset_starts = native_out
    tier_batches = tuple(
        TierCsrBatch(
            vocab_size=vocab_size if is_uniform_shorthand else tier.vocab_size,
            num_shards=tier.num_shards,
            offsets=torch.from_numpy(
                flat_off[tier_offset_starts[t] : tier_offset_starts[t + 1]]
            ),
            indices=torch.from_numpy(
                flat_idx[tier_nnz_starts[t] : tier_nnz_starts[t + 1]]
            ),
            values=torch.from_numpy(
                flat_val[tier_nnz_starts[t] : tier_nnz_starts[t + 1]]
            ),
        )
        for t, tier in enumerate(tiers)
    )
    return ShardedCsrBatch(
        batch_size=batch_size,
        vocab_size=vocab_size,
        tiers=tier_batches,
    )


def shard_csr(
    tfidf_tensor: torch.Tensor,
    embedding_tiers: Sequence[EmbeddingTierSpec] | int = 1,
) -> ShardedCsrBatch:
    """Convert a 2D CPU ``sparse_csr`` TF-IDF tensor into a :class:`ShardedCsrBatch`.

    ``embedding_tiers`` may be either a sequence of :class:`EmbeddingTierSpec`
    (for ``T >= 1`` tiers) or an integer ``num_shards >= 1`` shorthand for a
    single uniform vocabulary tier.
    """
    if not tfidf_tensor.is_sparse_csr:
        raise ValueError("Input tensor must be in sparse CSR format.")
    if tfidf_tensor.device.type != "cpu":
        raise ValueError("shard_csr expects a CPU tensor; shard before .to(device).")

    batch_size, vocab_size = tfidf_tensor.shape
    if isinstance(embedding_tiers, int):
        if embedding_tiers < 1:
            raise ValueError("num_shards must be at least 1.")
        is_uniform_shorthand = True
        tiers: tuple[EmbeddingTierSpec, ...] = (
            EmbeddingTierSpec(
                vocab_size=max(1, vocab_size),
                embedding_dim=1,
                num_shards=embedding_tiers,
            ),
        )
    else:
        if not embedding_tiers:
            raise ValueError("embedding_tiers must contain at least one tier.")
        if sum(t.vocab_size for t in embedding_tiers) != vocab_size:
            raise ValueError("CSR vocabulary dimension does not match embedding_tiers.")
        is_uniform_shorthand = False
        tiers = tuple(embedding_tiers)

    if len(tiers) == 1 and tiers[0].num_shards == 1:
        return ShardedCsrBatch(
            batch_size=batch_size,
            vocab_size=vocab_size,
            tiers=(
                TierCsrBatch(
                    vocab_size=vocab_size,
                    num_shards=1,
                    offsets=tfidf_tensor.crow_indices().to(dtype=torch.long),
                    indices=tfidf_tensor.col_indices().to(dtype=torch.long),
                    values=tfidf_tensor.values(),
                ),
            ),
        )

    indptr_np = np.ascontiguousarray(
        tfidf_tensor.crow_indices().to(dtype=torch.long).numpy(), dtype=np.int64
    )
    indices_np = np.ascontiguousarray(
        tfidf_tensor.col_indices().to(dtype=torch.long).numpy(), dtype=np.int64
    )
    values_np = np.ascontiguousarray(
        tfidf_tensor.values().to(dtype=torch.float32).numpy(), dtype=np.float32
    )
    tier_tuples = [(t.vocab_size, t.num_shards) for t in tiers]
    native_out = shard_csr_tiers(indptr_np, indices_np, values_np, tier_tuples)
    return sharded_csr_batch_from_native(
        native_out,
        tiers,
        batch_size=batch_size,
        vocab_size=vocab_size,
        is_uniform_shorthand=is_uniform_shorthand,
    )


class SparseTieredEmbeddingBag(nn.Module):
    """Frequency-tiered, modulo-sharded ``EmbeddingBag`` mapping ``V`` sparse features to ``D_0`` dims."""

    def __init__(
        self,
        tier_layers: Sequence[torch.Tensor],
        embedding_tiers: Sequence[EmbeddingTierSpec],
    ) -> None:
        super().__init__()
        if not embedding_tiers or len(tier_layers) != len(embedding_tiers):
            raise ValueError(
                "tier_layers and embedding_tiers must be non-empty and match in length."
            )

        specs = tuple(embedding_tiers)
        col_slices: list[tuple[int, int]] = []
        cursor = 0
        params: list[nn.Parameter] = []
        for t, (layer, spec) in enumerate(zip(tier_layers, specs, strict=True)):
            if layer.ndim != 2 or tuple(layer.shape) != (
                spec.embedding_dim,
                spec.vocab_size,
            ):
                raise ValueError(
                    f"Tier {t} layer shape {tuple(layer.shape)} != {(spec.embedding_dim, spec.vocab_size)}."
                )
            params.append(nn.Parameter(layer.T.contiguous()))
            col_slices.append((cursor, cursor + spec.output_dim))
            cursor += spec.output_dim

        self.tier_specs: tuple[EmbeddingTierSpec, ...] = specs
        self.tier_weights = nn.ParameterList(params)
        self._col_slices: tuple[tuple[int, int], ...] = tuple(col_slices)
        self._num_embeddings = sum(s.vocab_size for s in specs)
        self._output_dim = cursor

    @property
    def num_embeddings(self) -> int:
        return self._num_embeddings

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def device(self) -> torch.device:
        return self.tier_weights[0].device

    def tier_layers_logical(self) -> list[torch.Tensor]:
        """Return per-tier weight views in logical ``(embedding_dim, vocab_size)`` layout."""
        return [w.T for w in self.tier_weights]

    @staticmethod
    def _bag_forward(
        weight: torch.Tensor,
        batch_size: int,
        tier_batch: TierCsrBatch,
        spec: EmbeddingTierSpec,
    ) -> torch.Tensor:
        if tier_batch.vocab_size != spec.vocab_size:
            raise ValueError(
                f"Expected tier vocab_size {spec.vocab_size}, got {tier_batch.vocab_size}."
            )
        if tier_batch.num_shards != spec.num_shards:
            raise ValueError(
                f"Expected {spec.num_shards} embedding shards, got {tier_batch.num_shards}."
            )
        if tier_batch.device != weight.device:
            raise ValueError(
                "Sharded input batch and network weights must be on the same device."
            )
        out = F.embedding_bag(
            tier_batch.indices,
            weight,
            tier_batch.offsets,
            mode="sum",
            per_sample_weights=tier_batch.values.to(dtype=weight.dtype),
            include_last_offset=True,
        )
        return out.view(batch_size, spec.output_dim)

    def forward(self, batch: ShardedCsrBatch) -> torch.Tensor:
        if batch.vocab_size != self._num_embeddings:
            raise ValueError(
                f"Expected input dimension {self._num_embeddings}, got {batch.vocab_size}."
            )
        if len(batch.tiers) != len(self.tier_specs):
            raise ValueError(
                f"Expected {len(self.tier_specs)} tier batches, got {len(batch.tiers)}."
            )
        if len(self.tier_specs) == 1:
            return self._bag_forward(
                self.tier_weights[0],
                batch.batch_size,
                batch.tiers[0],
                self.tier_specs[0],
            )
        w0 = self.tier_weights[0]
        out = torch.empty(
            (batch.batch_size, self._output_dim), dtype=w0.dtype, device=w0.device
        )
        for weight, tier_batch, spec, (c0, c1) in zip(
            self.tier_weights,
            batch.tiers,
            self.tier_specs,
            self._col_slices,
            strict=True,
        ):
            out[:, c0:c1] = self._bag_forward(
                weight, batch.batch_size, tier_batch, spec
            )
        return out


def _as_2d_torch_layers(
    layers: Sequence[torch.Tensor | NDArray[np.float32]],
) -> list[torch.Tensor]:
    out = [
        layer
        if isinstance(layer, torch.Tensor)
        else torch.tensor(layer, dtype=torch.float32)
        for layer in layers
    ]
    if any(layer.ndim != 2 for layer in out):
        raise ValueError("Each layer must be a 2D matrix.")
    return out


class SparseToDenseNetwork(nn.Module):
    """Feedforward projection from :class:`SparseTieredEmbeddingBag` through ReLU MLP layers."""

    def __init__(
        self,
        *,
        embedding_tiers: Sequence[EmbeddingTierSpec],
        tier_layers: Sequence[torch.Tensor | NDArray[np.float32]],
        dense_layers: Sequence[torch.Tensor | NDArray[np.float32]],
        _legacy_embedding_relu: bool = False,
    ) -> None:
        super().__init__()
        if not dense_layers:
            raise ValueError("SparseToDenseNetwork requires at least one dense layer.")
        if _legacy_embedding_relu and (
            len(embedding_tiers) != 1 or embedding_tiers[0].num_shards != 1
        ):
            raise ValueError(
                "_legacy_embedding_relu is only valid for unsharded single-tier legacy models."
            )

        self.embedding_bag = SparseTieredEmbeddingBag(
            tier_layers=_as_2d_torch_layers(tier_layers),
            embedding_tiers=embedding_tiers,
        )
        dense_torch_layers = _as_2d_torch_layers(dense_layers)
        out_dim = self.embedding_bag.output_dim
        for next_layer in dense_torch_layers:
            if out_dim != next_layer.shape[1]:
                raise ValueError(
                    f"Layer shapes must form a valid feedforward network. "
                    f"Got output width {out_dim} followed by {tuple(next_layer.shape)}."
                )
            out_dim = int(next_layer.shape[0])

        self._legacy_embedding_relu = _legacy_embedding_relu
        self.dense_layers = nn.ParameterList(
            nn.Parameter(layer.contiguous()) for layer in dense_torch_layers
        )

    @property
    def device(self) -> torch.device:
        return self.embedding_bag.device

    @property
    def embedding_tiers(self) -> tuple[EmbeddingTierSpec, ...]:
        return self.embedding_bag.tier_specs

    @property
    def has_legacy_embedding_relu(self) -> bool:
        return self._legacy_embedding_relu

    @property
    def input_dim(self) -> int:
        return self.embedding_bag.num_embeddings

    @property
    def mlp_dims(self) -> tuple[int, ...]:
        return tuple(int(layer.shape[0]) for layer in self.dense_layers)

    @property
    def output_dim(self) -> int:
        return int(self.dense_layers[-1].shape[0])

    def shard_csr(self, tfidf_tensor: torch.Tensor) -> ShardedCsrBatch:
        return shard_csr(tfidf_tensor, self.embedding_tiers)

    def __repr__(self) -> str:
        tiers = self.embedding_tiers
        if len(tiers) == 1 and tiers[0].num_shards == 1:
            dims = [str(self.input_dim)]
        else:
            desc = " + ".join(
                f"{s.vocab_size}:{s.num_shards}×{s.embedding_dim}" for s in tiers
            )
            dims = [f"{self.input_dim} --[{desc}]--> {self.embedding_bag.output_dim}"]
        dims.extend(str(d) for d in self.mlp_dims)
        return f"SparseToDenseNetwork(architecture={' → '.join(dims)}, mlp_layers={len(self.dense_layers)}, device={self.device!r})"

    def forward(self, batch: ShardedCsrBatch) -> torch.Tensor:
        hidden = self.embedding_bag(batch)
        if self._legacy_embedding_relu:
            hidden = torch.relu(hidden)
        hidden = F.normalize(hidden, dim=-1)
        for layer in self.dense_layers[:-1]:
            hidden = F.normalize(torch.relu(hidden @ layer.T), dim=-1)
        return l2_normalize(hidden @ self.dense_layers[-1].T, dim=-1)
