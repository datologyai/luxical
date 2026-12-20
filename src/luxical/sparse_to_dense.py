"""Sparse-to-dense neural projection for TF-IDF document vectors."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from luxical._native import embedding_bag_u8_cpu, shard_csr_tiers
from luxical._triton_u8 import embedding_bag_u8_cuda
from luxical.misc_utils import l2_normalize

if TYPE_CHECKING:
    from luxical._native import NativeFeaturizer, ShardedCsrTuple
    from luxical.seq_branch import WriteGatedMinGRUBranch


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
    ``[0, tier.vocab_size)``. Hybrid sequence models also attach CPU
    ``(flat_tokens, doc_offsets)`` from the same tokenization pass.
    """

    batch_size: int
    vocab_size: int
    tiers: tuple[TierCsrBatch, ...]
    flat_tokens: NDArray[np.uint32] | None = None
    doc_offsets: NDArray[np.int64] | None = None

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError("ShardedCsrBatch requires at least one TierCsrBatch.")
        if (self.flat_tokens is None) != (self.doc_offsets is None):
            raise ValueError(
                "flat_tokens and doc_offsets must either both be set or both be None."
            )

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
            flat_tokens=self.flat_tokens,
            doc_offsets=self.doc_offsets,
        )

    def pin_memory(self) -> ShardedCsrBatch:
        return ShardedCsrBatch(
            batch_size=self.batch_size,
            vocab_size=self.vocab_size,
            tiers=tuple(tier.pin_memory() for tier in self.tiers),
            flat_tokens=self.flat_tokens,
            doc_offsets=self.doc_offsets,
        )


def sharded_csr_batch_from_native(
    native_out: ShardedCsrTuple,
    tiers: Sequence[EmbeddingTierSpec],
    *,
    batch_size: int,
    vocab_size: int,
    is_uniform_shorthand: bool = False,
    flat_tokens: NDArray[np.uint32] | None = None,
    doc_offsets: NDArray[np.int64] | None = None,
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
        flat_tokens=flat_tokens,
        doc_offsets=doc_offsets,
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


def quantize_rows_asymmetric_u8(
    weight_v_by_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a ``(V, D)`` float weight matrix to per-row asymmetric ``uint8``.

    Each row ``i`` satisfies ``W[i] ≈ qweight[i].float() * scales[i] + biases[i]``.
    """
    if weight_v_by_d.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor, got shape {tuple(weight_v_by_d.shape)}."
        )
    w = weight_v_by_d.detach().to(dtype=torch.float32)
    row_min = w.amin(dim=1)
    row_max = w.amax(dim=1)
    span = row_max - row_min
    scales = (span / 255.0).contiguous()
    biases = row_min.contiguous()
    inv_scale = torch.where(
        span > 0.0,
        255.0 / span.clamp(min=1e-30),
        torch.zeros_like(span),
    )
    qweight = (
        torch.round((w - biases.unsqueeze(1)) * inv_scale.unsqueeze(1))
        .clamp_(0.0, 255.0)
        .to(dtype=torch.uint8)
        .contiguous()
    )
    return qweight, scales, biases


def dequantize_rows_asymmetric_u8(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
) -> torch.Tensor:
    """Dequantize per-row asymmetric ``uint8`` weights back to ``float32``."""
    return qweight.to(dtype=torch.float32) * scales.unsqueeze(1) + biases.unsqueeze(1)


def _prepare_float_tier_weight(
    layer: torch.Tensor, target_dtype: torch.dtype | None
) -> torch.Tensor:
    transposed = layer.T
    dtype = target_dtype if target_dtype is not None else transposed.dtype
    if transposed.dtype != dtype:
        return transposed.to(dtype=dtype).contiguous()
    if not transposed.is_contiguous():
        return transposed.contiguous()
    # 1xN or Nx1 views share underlying (possibly mmap'd) storage.
    return transposed.clone()


def _prepare_quantized_tier(
    layer: torch.Tensor,
    spec: EmbeddingTierSpec,
    scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    tier_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    transposed = layer.T
    if scale is None or bias is None:
        return quantize_rows_asymmetric_u8(transposed)
    if layer.dtype != torch.uint8:
        raise ValueError(
            f"Pre-quantized tier {tier_index} weight must have dtype uint8, got {layer.dtype}."
        )
    qweight = transposed.contiguous().clone()
    scales = (
        scale.detach()
        .to(device=qweight.device, dtype=torch.float32)
        .contiguous()
        .clone()
    )
    biases = (
        bias.detach()
        .to(device=qweight.device, dtype=torch.float32)
        .contiguous()
        .clone()
    )
    if scales.shape != (spec.vocab_size,) or biases.shape != (spec.vocab_size,):
        raise ValueError(
            f"Tier {tier_index} scale/bias shape must be {(spec.vocab_size,)}, "
            f"got {tuple(scales.shape)} and {tuple(biases.shape)}."
        )
    return qweight, scales, biases


class SparseTieredEmbeddingBag(nn.Module):
    """Frequency-tiered, modulo-sharded ``EmbeddingBag`` mapping ``V`` sparse features to ``D_0`` dims."""

    def __init__(
        self,
        tier_layers: Sequence[torch.Tensor],
        embedding_tiers: Sequence[EmbeddingTierSpec],
        *,
        weight_dtype: torch.dtype | None = None,
        tier_scales: Sequence[torch.Tensor] | None = None,
        tier_biases: Sequence[torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if not embedding_tiers or len(tier_layers) != len(embedding_tiers):
            raise ValueError(
                "tier_layers and embedding_tiers must be non-empty and match in length."
            )
        if (tier_scales is None) != (tier_biases is None):
            raise ValueError(
                "tier_scales and tier_biases must either both be provided or both be None."
            )
        if tier_scales is not None and len(tier_scales) != len(embedding_tiers):
            raise ValueError(
                "tier_scales and tier_biases must match embedding_tiers in length."
            )

        quantized = weight_dtype == torch.uint8 or tier_scales is not None
        if quantized and weight_dtype not in (None, torch.uint8):
            raise ValueError(
                f"Cannot pass pre-quantized tier_scales/tier_biases with weight_dtype={weight_dtype}."
            )

        specs = tuple(embedding_tiers)
        for t, (layer, spec) in enumerate(zip(tier_layers, specs, strict=True)):
            if layer.ndim != 2 or tuple(layer.shape) != (
                spec.embedding_dim,
                spec.vocab_size,
            ):
                raise ValueError(
                    f"Tier {t} layer shape {tuple(layer.shape)} != {(spec.embedding_dim, spec.vocab_size)}."
                )

        self.tier_specs: tuple[EmbeddingTierSpec, ...] = specs
        col_slices: list[tuple[int, int]] = []
        cursor = 0
        for spec in specs:
            col_slices.append((cursor, cursor + spec.output_dim))
            cursor += spec.output_dim
        self._col_slices: tuple[tuple[int, int], ...] = tuple(col_slices)
        self._num_embeddings = sum(s.vocab_size for s in specs)
        self._output_dim = cursor

        if quantized:
            self.tier_weights = nn.ParameterList()
            for t, (layer, spec) in enumerate(zip(tier_layers, specs, strict=True)):
                sc = tier_scales[t] if tier_scales is not None else None
                bi = tier_biases[t] if tier_biases is not None else None
                qweight, scales, biases = _prepare_quantized_tier(
                    layer, spec, sc, bi, t
                )
                self.register_buffer(f"tier_qweight_{t}", qweight)
                self.register_buffer(f"tier_scale_{t}", scales)
                self.register_buffer(f"tier_bias_{t}", biases)
            self.training = False
        else:
            self.tier_weights = nn.ParameterList(
                [
                    nn.Parameter(_prepare_float_tier_weight(layer, weight_dtype))
                    for layer in tier_layers
                ]
            )

    @property
    def weight_dtype(self) -> torch.dtype:
        if len(self.tier_weights) > 0:
            return self.tier_weights[0].dtype
        return self.tier_qweights[0].dtype

    @property
    def is_quantized(self) -> bool:
        return self.weight_dtype == torch.uint8

    @property
    def tier_qweights(self) -> tuple[torch.Tensor, ...]:
        if len(self.tier_weights) > 0:
            return ()
        return tuple(
            getattr(self, f"tier_qweight_{t}") for t in range(len(self.tier_specs))
        )

    @property
    def tier_scales(self) -> tuple[torch.Tensor, ...]:
        if len(self.tier_weights) > 0:
            return ()
        return tuple(
            getattr(self, f"tier_scale_{t}") for t in range(len(self.tier_specs))
        )

    @property
    def tier_biases(self) -> tuple[torch.Tensor, ...]:
        if len(self.tier_weights) > 0:
            return ()
        return tuple(
            getattr(self, f"tier_bias_{t}") for t in range(len(self.tier_specs))
        )

    @property
    def num_embeddings(self) -> int:
        return self._num_embeddings

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def device(self) -> torch.device:
        if self.is_quantized:
            return self.tier_qweights[0].device
        return self.tier_weights[0].device

    def train(self, mode: bool = True) -> SparseTieredEmbeddingBag:
        if mode and self.is_quantized:
            raise RuntimeError(
                "Quantized SparseTieredEmbeddingBag is inference-only and does not support train(True)."
            )
        return super().train(mode)

    def tier_layers_logical(self) -> list[torch.Tensor]:
        """Return per-tier weight views in logical ``(embedding_dim, vocab_size)`` layout."""
        if self.is_quantized:
            return [q.T for q in self.tier_qweights]
        return [w.T for w in self.tier_weights]

    def quantize_uint8(self) -> SparseTieredEmbeddingBag:
        """Return an inference-only asymmetric ``uint8`` copy of this embedding bag."""
        if self.is_quantized:
            return SparseTieredEmbeddingBag(
                tier_layers=self.tier_layers_logical(),
                embedding_tiers=self.tier_specs,
                tier_scales=self.tier_scales,
                tier_biases=self.tier_biases,
            )
        return SparseTieredEmbeddingBag(
            tier_layers=[w.detach().T for w in self.tier_weights],
            embedding_tiers=self.tier_specs,
            weight_dtype=torch.uint8,
        )

    def dequantize(
        self, dtype: torch.dtype = torch.float32
    ) -> SparseTieredEmbeddingBag:
        """Return a floating-point copy of this embedding bag."""
        if not self.is_quantized:
            return SparseTieredEmbeddingBag(
                tier_layers=[w.detach().T for w in self.tier_weights],
                embedding_tiers=self.tier_specs,
                weight_dtype=dtype,
            )
        float_tiers = [
            dequantize_rows_asymmetric_u8(q, s, b).T.contiguous()
            for q, s, b in zip(
                self.tier_qweights, self.tier_scales, self.tier_biases, strict=True
            )
        ]
        return SparseTieredEmbeddingBag(
            tier_layers=float_tiers,
            embedding_tiers=self.tier_specs,
            weight_dtype=dtype,
        )

    @staticmethod
    def _validate_tier_batch(
        device: torch.device,
        tier_batch: TierCsrBatch,
        spec: EmbeddingTierSpec,
    ) -> None:
        if tier_batch.vocab_size != spec.vocab_size:
            raise ValueError(
                f"Expected tier vocab_size {spec.vocab_size}, got {tier_batch.vocab_size}."
            )
        if tier_batch.num_shards != spec.num_shards:
            raise ValueError(
                f"Expected {spec.num_shards} embedding shards, got {tier_batch.num_shards}."
            )
        if tier_batch.device != device:
            raise ValueError(
                "Sharded input batch and network weights must be on the same device."
            )

    def _forward_tier(
        self,
        tier_index: int,
        batch_size: int,
        tier_batch: TierCsrBatch,
        spec: EmbeddingTierSpec,
    ) -> torch.Tensor:
        if not self.is_quantized:
            weight = self.tier_weights[tier_index]
            self._validate_tier_batch(weight.device, tier_batch, spec)
            out = F.embedding_bag(
                tier_batch.indices,
                weight,
                tier_batch.offsets,
                mode="sum",
                per_sample_weights=tier_batch.values.to(dtype=weight.dtype),
                include_last_offset=True,
            )
            return out.view(batch_size, spec.output_dim)

        qweight: torch.Tensor = getattr(self, f"tier_qweight_{tier_index}")
        scales: torch.Tensor = getattr(self, f"tier_scale_{tier_index}")
        biases: torch.Tensor = getattr(self, f"tier_bias_{tier_index}")
        self._validate_tier_batch(qweight.device, tier_batch, spec)
        if tier_batch.values.requires_grad:
            raise RuntimeError(
                "Quantized SparseTieredEmbeddingBag does not support autograd."
            )
        if qweight.device.type == "cpu":
            out_np = embedding_bag_u8_cpu(
                qweight.contiguous().numpy(),
                scales.contiguous().numpy(),
                biases.contiguous().numpy(),
                tier_batch.indices.to(dtype=torch.int64).contiguous().numpy(),
                tier_batch.offsets.to(dtype=torch.int64).contiguous().numpy(),
                tier_batch.values.to(dtype=torch.float32).contiguous().numpy(),
            )
            return torch.from_numpy(out_np).view(batch_size, spec.output_dim)
        if qweight.device.type == "cuda":
            out = embedding_bag_u8_cuda(
                qweight,
                scales,
                biases,
                tier_batch.indices,
                tier_batch.offsets,
                tier_batch.values,
            )
            return out.view(batch_size, spec.output_dim)
        raise NotImplementedError(
            f"Quantized uint8 EmbeddingBag is supported on CPU and CUDA only, got {qweight.device}."
        )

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
            return self._forward_tier(
                0, batch.batch_size, batch.tiers[0], self.tier_specs[0]
            )
        out_dtype = torch.float32 if self.is_quantized else self.weight_dtype
        out = torch.empty(
            (batch.batch_size, self._output_dim),
            dtype=out_dtype,
            device=self.device,
        )
        for t, (tier_batch, spec, (c0, c1)) in enumerate(
            zip(batch.tiers, self.tier_specs, self._col_slices, strict=True)
        ):
            out[:, c0:c1] = self._forward_tier(t, batch.batch_size, tier_batch, spec)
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
    """Feedforward projection from :class:`SparseTieredEmbeddingBag` (and optional WG1 sequence branch) through ReLU MLP layers."""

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
        seq_branch: WriteGatedMinGRUBranch | None = None,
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
        if _legacy_embedding_relu and seq_branch is not None:
            raise ValueError(
                "_legacy_embedding_relu cannot be combined with seq_branch."
            )

        self.embedding_bag = SparseTieredEmbeddingBag(
            tier_layers=_as_2d_torch_layers(tier_layers),
            embedding_tiers=embedding_tiers,
            weight_dtype=embedding_bag_dtype,
            tier_scales=tier_scales,
            tier_biases=tier_biases,
        )
        self.seq_branch = seq_branch
        dense_torch_layers = _as_2d_torch_layers(dense_layers)
        out_dim = self.embedding_bag.output_dim + (
            seq_branch.output_dim if seq_branch is not None else 0
        )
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

    @property
    def is_embedding_bag_quantized(self) -> bool:
        return self.embedding_bag.is_quantized

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        if self.seq_branch is not None:
            self.seq_branch.invalidate_folded_cache()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def lexical_and_fusion_parameters(self) -> list[nn.Parameter]:
        """Parameters optimized with the base Luxical learning rate (bag, fusion norm/scale, MLP)."""
        params: list[nn.Parameter] = list(self.embedding_bag.parameters())
        if self.seq_branch is not None:
            params.extend(self.seq_branch.fusion_parameters())
        params.extend(self.dense_layers.parameters())
        return params

    def seq_branch_parameters(self) -> list[nn.Parameter]:
        """Sequence backbone parameters (empty for pure-BoW models)."""
        if self.seq_branch is None:
            return []
        return self.seq_branch.seq_parameters()

    def _with_embedding_bag(
        self, embedding_bag: SparseTieredEmbeddingBag
    ) -> SparseToDenseNetwork:
        clone = object.__new__(SparseToDenseNetwork)
        nn.Module.__init__(clone)
        clone._legacy_embedding_relu = self._legacy_embedding_relu
        clone.embedding_bag = embedding_bag
        clone.seq_branch = (
            copy.deepcopy(self.seq_branch) if self.seq_branch is not None else None
        )
        clone.dense_layers = nn.ParameterList(
            nn.Parameter(layer.detach().contiguous().clone())
            for layer in self.dense_layers
        )
        if embedding_bag.is_quantized:
            clone.eval()
            if clone.seq_branch is not None and embedding_bag.device.type == "cpu":
                clone.seq_branch.fold_for_cpu(embedding_bag)
        return clone

    def quantize_embedding_bag(self) -> SparseToDenseNetwork:
        """Return an inference-only copy with an asymmetric ``uint8`` embedding bag."""
        return self._with_embedding_bag(self.embedding_bag.quantize_uint8())

    def dequantize_embedding_bag(
        self, dtype: torch.dtype = torch.float32
    ) -> SparseToDenseNetwork:
        """Return a floating-point copy with a dequantized embedding bag."""
        return self._with_embedding_bag(self.embedding_bag.dequantize(dtype))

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
        if self.seq_branch is not None:
            dims[-1] = (
                f"{dims[-1]} + WG1({self.seq_branch.state_dim}d->{self.seq_branch.output_dim})"
            )
        dims.extend(str(d) for d in self.mlp_dims)
        return f"SparseToDenseNetwork(architecture={' → '.join(dims)}, mlp_layers={len(self.dense_layers)}, device={self.device!r})"

    def forward(
        self,
        batch: ShardedCsrBatch,
        *,
        native_featurizer: NativeFeaturizer | None = None,
    ) -> torch.Tensor:
        hidden = self.embedding_bag(batch)
        target_dtype = self.dense_layers[0].dtype
        if hidden.dtype != target_dtype:
            hidden = hidden.to(dtype=target_dtype)
        if self._legacy_embedding_relu:
            hidden = torch.relu(hidden)
        hidden = F.normalize(hidden, dim=-1)
        if self.seq_branch is not None:
            if batch.flat_tokens is None or batch.doc_offsets is None:
                raise ValueError(
                    "Hybrid SparseToDenseNetwork requires flat_tokens and doc_offsets on ShardedCsrBatch."
                )
            z_seq = self.seq_branch.forward_ragged(
                batch.flat_tokens,
                batch.doc_offsets,
                self.embedding_bag,
                native_featurizer=native_featurizer,
            )
            hidden = torch.cat([hidden, z_seq.to(dtype=target_dtype)], dim=-1)
        for layer in self.dense_layers[:-1]:
            hidden = F.normalize(torch.relu(hidden @ layer.T), dim=-1)
        return l2_normalize(hidden @ self.dense_layers[-1].T, dim=-1)
