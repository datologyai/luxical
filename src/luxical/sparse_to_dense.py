"""Sparse-to-dense neural projection for TF-IDF document vectors."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from luxical._native import embedding_bag_u8_cpu, gather_sharded_rows, shard_csr_tiers
from luxical._triton_u8 import embedding_bag_u8_cuda
from luxical.misc_utils import l2_normalize
from luxical.quantization import (
    dequantize_rows_asymmetric_u8,
    quantize_rows_asymmetric_u8,
)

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

    def select_rows(
        self, row_indices: Sequence[int] | NDArray[np.integer] | torch.Tensor
    ) -> TierCsrBatch:
        """Gather a compact CPU minibatch for arbitrary (e.g. shuffled) document rows."""
        if self.device.type != "cpu":
            raise ValueError("select_rows requires a CPU TierCsrBatch.")
        rows = _as_contiguous_row_indices(row_indices)
        out_offsets, out_indices, out_values = gather_sharded_rows(
            self.offsets.contiguous().numpy(),
            self.indices.contiguous().numpy(),
            self.values.contiguous().numpy(),
            rows,
            self.num_shards,
        )
        return TierCsrBatch(
            vocab_size=self.vocab_size,
            num_shards=self.num_shards,
            offsets=torch.from_numpy(out_offsets),
            indices=torch.from_numpy(out_indices),
            values=torch.from_numpy(out_values),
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

    def select_rows(
        self, row_indices: Sequence[int] | NDArray[np.integer] | torch.Tensor
    ) -> ShardedCsrBatch:
        """Gather a compact CPU minibatch for the given document row indices.

        Useful for multi-epoch training / fine-tuning where a corpus is featurized
        once on CPU and shuffled minibatches are drawn across epochs without
        re-tokenizing.
        """
        if self.device.type != "cpu":
            raise ValueError("select_rows requires a CPU ShardedCsrBatch.")
        rows = _as_contiguous_row_indices(row_indices)
        return ShardedCsrBatch(
            batch_size=int(rows.shape[0]),
            vocab_size=self.vocab_size,
            tiers=tuple(tier.select_rows(rows) for tier in self.tiers),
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

    indptr_np = tfidf_tensor.crow_indices().to(dtype=torch.long).contiguous().numpy()
    indices_np = tfidf_tensor.col_indices().to(dtype=torch.long).contiguous().numpy()
    values_np = tfidf_tensor.values().to(dtype=torch.float32).contiguous().numpy()
    tier_tuples = [(t.vocab_size, t.num_shards) for t in tiers]
    native_out = shard_csr_tiers(indptr_np, indices_np, values_np, tier_tuples)
    return sharded_csr_batch_from_native(
        native_out,
        tiers,
        batch_size=batch_size,
        vocab_size=vocab_size,
        is_uniform_shorthand=is_uniform_shorthand,
    )


@runtime_checkable
class TieredEmbeddingBag(Protocol):
    """Protocol uniting floating-point and quantized tiered embedding bags."""

    is_quantized: bool
    tier_specs: tuple[EmbeddingTierSpec, ...]

    @property
    def num_embeddings(self) -> int: ...

    @property
    def output_dim(self) -> int: ...

    @property
    def weight_dtype(self) -> torch.dtype: ...

    @property
    def device(self) -> torch.device: ...

    def tier_layers_logical(self) -> list[torch.Tensor]: ...

    def quantize_uint8(self) -> QuantizedSparseTieredEmbeddingBag: ...

    def dequantize(
        self, dtype: torch.dtype = torch.float32
    ) -> SparseTieredEmbeddingBag: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...

    def __call__(self, batch: ShardedCsrBatch) -> torch.Tensor: ...


class SparseTieredEmbeddingBag(nn.Module):
    """Frequency-tiered, modulo-sharded floating-point ``EmbeddingBag`` mapping ``V`` sparse features to ``D_0`` dims."""

    is_quantized: bool = False

    def __init__(
        self,
        tier_layers: Sequence[torch.Tensor],
        embedding_tiers: Sequence[EmbeddingTierSpec],
        *,
        weight_dtype: torch.dtype | None = None,
    ) -> None:
        if weight_dtype == torch.uint8:
            raise ValueError(
                "Use QuantizedSparseTieredEmbeddingBag for uint8 embedding bags."
            )
        super().__init__()
        specs, col_slices, num_embeddings, output_dim = _validate_tier_layers(
            tier_layers, embedding_tiers
        )
        self.tier_specs: tuple[EmbeddingTierSpec, ...] = specs
        self._col_slices: tuple[tuple[int, int], ...] = col_slices
        self._num_embeddings = num_embeddings
        self._output_dim = output_dim
        # Copy each tier into owned contiguous (vocab_size, embedding_dim) storage.
        tier_weights: list[nn.Parameter] = []
        for layer in tier_layers:
            transposed = layer.T
            dtype = weight_dtype if weight_dtype is not None else transposed.dtype
            if transposed.dtype != dtype:
                prepared = transposed.to(dtype=dtype).contiguous()
            elif not transposed.is_contiguous():
                prepared = transposed.contiguous()
            else:
                # 1xN or Nx1 views share underlying (possibly mmap'd) storage.
                prepared = transposed.clone()
            tier_weights.append(nn.Parameter(prepared))
        self.tier_weights = nn.ParameterList(tier_weights)

    @property
    def num_embeddings(self) -> int:
        return self._num_embeddings

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def weight_dtype(self) -> torch.dtype:
        return self.tier_weights[0].dtype

    @property
    def device(self) -> torch.device:
        return self.tier_weights[0].device

    def tier_layers_logical(self) -> list[torch.Tensor]:
        """Return per-tier weight views in logical ``(embedding_dim, vocab_size)`` layout."""
        return [w.T for w in self.tier_weights]

    def quantize_uint8(self) -> QuantizedSparseTieredEmbeddingBag:
        """Return an inference-only asymmetric ``uint8`` copy of this embedding bag."""
        quantized = [quantize_rows_asymmetric_u8(w.detach()) for w in self.tier_weights]
        return QuantizedSparseTieredEmbeddingBag(
            tier_layers=[q.T for q, _, _ in quantized],
            embedding_tiers=self.tier_specs,
            tier_scales=[s for _, s, _ in quantized],
            tier_biases=[b for _, _, b in quantized],
        )

    def dequantize(
        self, dtype: torch.dtype = torch.float32
    ) -> SparseTieredEmbeddingBag:
        """Return a floating-point copy of this embedding bag cast to ``dtype``."""
        return SparseTieredEmbeddingBag(
            tier_layers=[w.detach().T for w in self.tier_weights],
            embedding_tiers=self.tier_specs,
            weight_dtype=dtype,
        )

    def _forward_tier(
        self,
        tier_index: int,
        batch_size: int,
        tier_batch: TierCsrBatch,
        spec: EmbeddingTierSpec,
    ) -> torch.Tensor:
        weight = self.tier_weights[tier_index]
        _validate_tier_batch(weight.device, tier_batch, spec)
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
        return _forward_tiered_bag(
            batch,
            self.tier_specs,
            self._col_slices,
            self._num_embeddings,
            self._output_dim,
            self.weight_dtype,
            self.device,
            self._forward_tier,
        )


class QuantizedSparseTieredEmbeddingBag(nn.Module):
    """Inference-only asymmetric ``uint8`` frequency-tiered ``EmbeddingBag``."""

    is_quantized: bool = True

    def __init__(
        self,
        tier_layers: Sequence[torch.Tensor],
        embedding_tiers: Sequence[EmbeddingTierSpec],
        *,
        tier_scales: Sequence[torch.Tensor],
        tier_biases: Sequence[torch.Tensor],
    ) -> None:
        if len(tier_scales) != len(embedding_tiers) or len(tier_biases) != len(
            embedding_tiers
        ):
            msg = "tier_scales and tier_biases must match embedding_tiers in length."
            raise ValueError(msg)
        super().__init__()
        specs, col_slices, num_embeddings, output_dim = _validate_tier_layers(
            tier_layers, embedding_tiers
        )
        self.tier_specs: tuple[EmbeddingTierSpec, ...] = specs
        self._col_slices: tuple[tuple[int, int], ...] = col_slices
        self._num_embeddings = num_embeddings
        self._output_dim = output_dim

        # Validate and clone pre-quantized uint8 buffers into owned contiguous storage.
        tier_modules: list[_QuantizedTier] = []
        for t, (layer, spec) in enumerate(
            zip(tier_layers, self.tier_specs, strict=True)
        ):
            if layer.dtype != torch.uint8:
                msg = f"Quantized tier {t} weight must have dtype uint8, got {layer.dtype}."
                raise ValueError(msg)
            qweight = layer.T.contiguous().clone()
            scales = (
                tier_scales[t]
                .detach()
                .to(device=qweight.device, dtype=torch.float32)
                .contiguous()
                .clone()
            )
            biases = (
                tier_biases[t]
                .detach()
                .to(device=qweight.device, dtype=torch.float32)
                .contiguous()
                .clone()
            )
            expected_shape = (spec.vocab_size,)
            if scales.shape != expected_shape or biases.shape != expected_shape:
                msg = (
                    f"Tier {t} scale/bias shape must be {expected_shape}, "
                    f"got {tuple(scales.shape)} and {tuple(biases.shape)}."
                )
                raise ValueError(msg)
            tier_modules.append(_QuantizedTier(qweight, scales, biases))
        self._tiers = nn.ModuleList(tier_modules)
        self.training = False

    @classmethod
    def from_float_tiers(
        cls,
        tier_layers: Sequence[torch.Tensor],
        embedding_tiers: Sequence[EmbeddingTierSpec],
    ) -> QuantizedSparseTieredEmbeddingBag:
        """Quantize floating-point ``(embedding_dim, vocab_size)`` tier layers to asymmetric ``uint8``."""
        _validate_tier_layers(tier_layers, embedding_tiers)
        quantized = [quantize_rows_asymmetric_u8(layer.T) for layer in tier_layers]
        return cls(
            tier_layers=[q.T for q, _, _ in quantized],
            embedding_tiers=embedding_tiers,
            tier_scales=[s for _, s, _ in quantized],
            tier_biases=[b for _, _, b in quantized],
        )

    @property
    def tiers(self) -> tuple[_QuantizedTier, ...]:
        return tuple(self._tiers)  # type: ignore[arg-type]

    @property
    def num_embeddings(self) -> int:
        return self._num_embeddings

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def weight_dtype(self) -> torch.dtype:
        return torch.uint8

    @property
    def device(self) -> torch.device:
        return self.tiers[0].qweight.device

    def train(self, mode: bool = True) -> QuantizedSparseTieredEmbeddingBag:
        if mode:
            raise RuntimeError(
                "QuantizedSparseTieredEmbeddingBag is inference-only and does not support train(True)."
            )
        return super().train(mode)

    def tier_layers_logical(self) -> list[torch.Tensor]:
        """Return per-tier quantized weight views in logical ``(embedding_dim, vocab_size)`` layout."""
        return [tier.qweight.T for tier in self.tiers]

    def quantize_uint8(self) -> QuantizedSparseTieredEmbeddingBag:
        """Return a copy of this quantized embedding bag."""
        return QuantizedSparseTieredEmbeddingBag(
            tier_layers=self.tier_layers_logical(),
            embedding_tiers=self.tier_specs,
            tier_scales=[tier.scales for tier in self.tiers],
            tier_biases=[tier.biases for tier in self.tiers],
        )

    def dequantize(
        self, dtype: torch.dtype = torch.float32
    ) -> SparseTieredEmbeddingBag:
        """Return a trainable floating-point copy of this embedding bag."""
        float_tiers = [
            dequantize_rows_asymmetric_u8(
                tier.qweight, tier.scales, tier.biases
            ).T.contiguous()
            for tier in self.tiers
        ]
        return SparseTieredEmbeddingBag(
            tier_layers=float_tiers,
            embedding_tiers=self.tier_specs,
            weight_dtype=dtype,
        )

    def _forward_tier(
        self,
        tier_index: int,
        batch_size: int,
        tier_batch: TierCsrBatch,
        spec: EmbeddingTierSpec,
    ) -> torch.Tensor:
        tier = self.tiers[tier_index]
        _validate_tier_batch(tier.qweight.device, tier_batch, spec)
        if tier_batch.values.requires_grad:
            raise RuntimeError(
                "QuantizedSparseTieredEmbeddingBag does not support autograd."
            )
        if tier.qweight.device.type == "cpu":
            out_np = embedding_bag_u8_cpu(
                tier.qweight.contiguous().numpy(),
                tier.scales.contiguous().numpy(),
                tier.biases.contiguous().numpy(),
                tier_batch.indices.contiguous().numpy(),
                tier_batch.offsets.contiguous().numpy(),
                tier_batch.values.contiguous().numpy(),
            )
            return torch.from_numpy(out_np).view(batch_size, spec.output_dim)
        if tier.qweight.device.type == "cuda":
            out = embedding_bag_u8_cuda(
                tier.qweight,
                tier.scales,
                tier.biases,
                tier_batch.indices,
                tier_batch.offsets,
                tier_batch.values,
            )
            return out.view(batch_size, spec.output_dim)
        raise NotImplementedError(
            f"Quantized uint8 EmbeddingBag is supported on CPU and CUDA only, got {tier.qweight.device}."
        )

    def forward(self, batch: ShardedCsrBatch) -> torch.Tensor:
        return _forward_tiered_bag(
            batch,
            self.tier_specs,
            self._col_slices,
            self._num_embeddings,
            self._output_dim,
            torch.float32,
            self.device,
            self._forward_tier,
        )


class SparseToDenseNetwork(nn.Module):
    """Feedforward projection from :class:`SparseTieredEmbeddingBag` through ReLU MLP layers."""

    def __init__(
        self,
        *,
        embedding_tiers: Sequence[EmbeddingTierSpec],
        tier_layers: Sequence[torch.Tensor | NDArray[np.float32]],
        dense_layers: Sequence[torch.Tensor | NDArray[np.float32]],
        _legacy_embedding_relu: bool = False,
        embedding_bag_dtype: torch.dtype | None = None,
        tier_scales: Sequence[torch.Tensor] | None = None,
        tier_biases: Sequence[torch.Tensor] | None = None,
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

        torch_tier_layers = _as_2d_torch_layers(tier_layers)
        if (tier_scales is None) != (tier_biases is None):
            msg = "tier_scales and tier_biases must either both be provided or both be None."
            raise ValueError(msg)
        has_prequantized = tier_scales is not None and tier_biases is not None
        if has_prequantized and embedding_bag_dtype not in (None, torch.uint8):
            msg = f"Cannot pass pre-quantized tier_scales/tier_biases with embedding_bag_dtype={embedding_bag_dtype}."
            raise ValueError(msg)
        self.embedding_bag: TieredEmbeddingBag
        if tier_scales is not None and tier_biases is not None:
            self.embedding_bag = QuantizedSparseTieredEmbeddingBag(
                tier_layers=torch_tier_layers,
                embedding_tiers=embedding_tiers,
                tier_scales=tier_scales,
                tier_biases=tier_biases,
            )
        elif embedding_bag_dtype == torch.uint8:
            self.embedding_bag = QuantizedSparseTieredEmbeddingBag.from_float_tiers(
                tier_layers=torch_tier_layers,
                embedding_tiers=embedding_tiers,
            )
        else:
            self.embedding_bag = SparseTieredEmbeddingBag(
                tier_layers=torch_tier_layers,
                embedding_tiers=embedding_tiers,
                weight_dtype=embedding_bag_dtype,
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
            nn.Parameter(layer.contiguous().clone()) for layer in dense_torch_layers
        )
        if self.embedding_bag.is_quantized:
            self.eval()

    def _with_embedding_bag(
        self, embedding_bag: TieredEmbeddingBag
    ) -> SparseToDenseNetwork:
        clone = object.__new__(SparseToDenseNetwork)
        nn.Module.__init__(clone)
        clone._legacy_embedding_relu = self._legacy_embedding_relu
        clone.embedding_bag = embedding_bag
        clone.dense_layers = self.dense_layers
        if embedding_bag.is_quantized:
            clone.eval()
        return clone

    def with_quantized_embedding_bag(self) -> SparseToDenseNetwork:
        """Return a shallow copy with an inference-only asymmetric ``uint8`` embedding bag."""
        return self._with_embedding_bag(self.embedding_bag.quantize_uint8())

    def with_dequantized_embedding_bag(
        self, dtype: torch.dtype = torch.float32
    ) -> SparseToDenseNetwork:
        """Return a shallow copy with a dequantized floating-point embedding bag."""
        return self._with_embedding_bag(self.embedding_bag.dequantize(dtype))

    @property
    def device(self) -> torch.device:
        return self.embedding_bag.device

    @property
    def embedding_tiers(self) -> tuple[EmbeddingTierSpec, ...]:
        return self.embedding_bag.tier_specs

    @property
    def input_dim(self) -> int:
        return self.embedding_bag.num_embeddings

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
        dims.extend(str(int(layer.shape[0])) for layer in self.dense_layers)
        return f"SparseToDenseNetwork(architecture={' → '.join(dims)}, mlp_layers={len(self.dense_layers)}, device={self.device!r})"

    def forward(self, batch: ShardedCsrBatch) -> torch.Tensor:
        hidden = self.embedding_bag(batch)
        target_dtype = self.dense_layers[0].dtype
        if hidden.dtype != target_dtype:
            hidden = hidden.to(dtype=target_dtype)
        if self._legacy_embedding_relu:
            hidden = torch.relu(hidden)
        hidden = F.normalize(hidden, dim=-1)
        for layer in self.dense_layers[:-1]:
            hidden = F.normalize(torch.relu(hidden @ layer.T), dim=-1)
        return l2_normalize(hidden @ self.dense_layers[-1].T, dim=-1)


class _QuantizedTier(nn.Module):
    """Typed buffer container for one asymmetric ``uint8`` embedding tier."""

    qweight: torch.Tensor
    scales: torch.Tensor
    biases: torch.Tensor

    def __init__(
        self, qweight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
    ) -> None:
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("biases", biases)


def _as_contiguous_row_indices(
    row_indices: Sequence[int] | NDArray[np.integer] | torch.Tensor,
) -> NDArray[np.int64]:
    if isinstance(row_indices, torch.Tensor):
        arr = np.ascontiguousarray(row_indices.detach().cpu().numpy(), dtype=np.int64)
    else:
        arr = np.ascontiguousarray(row_indices, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"row_indices must be 1D, got shape {arr.shape}.")
    return arr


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


def _validate_tier_layers(
    tier_layers: Sequence[torch.Tensor],
    embedding_tiers: Sequence[EmbeddingTierSpec],
) -> tuple[tuple[EmbeddingTierSpec, ...], tuple[tuple[int, int], ...], int, int]:
    if not embedding_tiers or len(tier_layers) != len(embedding_tiers):
        msg = "tier_layers and embedding_tiers must be non-empty and match in length."
        raise ValueError(msg)
    specs = tuple(embedding_tiers)
    for t, (layer, spec) in enumerate(zip(tier_layers, specs, strict=True)):
        expected = (spec.embedding_dim, spec.vocab_size)
        if layer.ndim != 2 or tuple(layer.shape) != expected:
            msg = f"Tier {t} layer shape {tuple(layer.shape)} != {expected}."
            raise ValueError(msg)
    col_slices: list[tuple[int, int]] = []
    cursor = 0
    for spec in specs:
        col_slices.append((cursor, cursor + spec.output_dim))
        cursor += spec.output_dim
    return specs, tuple(col_slices), sum(s.vocab_size for s in specs), cursor


def _validate_tier_batch(
    device: torch.device,
    tier_batch: TierCsrBatch,
    spec: EmbeddingTierSpec,
) -> None:
    if tier_batch.vocab_size != spec.vocab_size:
        msg = (
            f"Expected tier vocab_size {spec.vocab_size}, got {tier_batch.vocab_size}."
        )
        raise ValueError(msg)
    if tier_batch.num_shards != spec.num_shards:
        msg = (
            f"Expected {spec.num_shards} embedding shards, got {tier_batch.num_shards}."
        )
        raise ValueError(msg)
    if tier_batch.device != device:
        msg = "Sharded input batch and network weights must be on the same device."
        raise ValueError(msg)


def _forward_tiered_bag(
    batch: ShardedCsrBatch,
    tier_specs: tuple[EmbeddingTierSpec, ...],
    col_slices: tuple[tuple[int, int], ...],
    num_embeddings: int,
    output_dim: int,
    out_dtype: torch.dtype,
    device: torch.device,
    forward_tier: Callable[[int, int, TierCsrBatch, EmbeddingTierSpec], torch.Tensor],
) -> torch.Tensor:
    if batch.vocab_size != num_embeddings:
        msg = f"Expected input dimension {num_embeddings}, got {batch.vocab_size}."
        raise ValueError(msg)
    if len(batch.tiers) != len(tier_specs):
        msg = f"Expected {len(tier_specs)} tier batches, got {len(batch.tiers)}."
        raise ValueError(msg)
    if len(tier_specs) == 1:
        return forward_tier(0, batch.batch_size, batch.tiers[0], tier_specs[0])
    out = torch.empty((batch.batch_size, output_dim), dtype=out_dtype, device=device)
    for t, (tier_batch, spec, (c0, c1)) in enumerate(
        zip(batch.tiers, tier_specs, col_slices, strict=True)
    ):
        out[:, c0:c1] = forward_tier(t, batch.batch_size, tier_batch, spec)
    return out
