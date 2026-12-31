"""Sparse-to-dense neural projection for TF-IDF document vectors."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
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
    from luxical._native import NativeFeaturizer, ShardedCsrTuple
    from luxical.sequence import SequenceEncoder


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
        assert self.vocab_size >= 1 and self.embedding_dim >= 1 and self.num_shards >= 1

    @property
    def output_dim(self) -> int:
        return self.num_shards * self.embedding_dim


def tier_index_ranges(
    embedding_tiers: Sequence[EmbeddingTierSpec],
) -> tuple[tuple[int, int], ...]:
    """Return half-open global CSR column intervals ``(low_t, high_t)`` per tier."""
    assert embedding_tiers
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
    ``[0, tier.vocab_size)``. Hybrid sequence models also attach CPU
    ``(flat_tokens, doc_offsets)`` from the same tokenization pass.
    """

    batch_size: int
    vocab_size: int
    tiers: tuple[TierCsrBatch, ...]
    flat_tokens: NDArray[np.uint32] | None = None
    doc_offsets: NDArray[np.int64] | None = None

    def __post_init__(self) -> None:
        assert self.tiers
        assert (self.flat_tokens is None) == (self.doc_offsets is None)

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
        flat_tokens: NDArray[np.uint32] | None = None
        doc_offsets: NDArray[np.int64] | None = None
        if self.flat_tokens is not None and self.doc_offsets is not None:
            starts = self.doc_offsets[rows]
            ends = self.doc_offsets[rows + 1]
            lengths = ends - starts
            new_offsets = np.empty(rows.shape[0] + 1, dtype=np.int64)
            new_offsets[0] = 0
            np.cumsum(lengths, out=new_offsets[1:])
            new_tokens = np.empty(int(new_offsets[-1]), dtype=np.uint32)
            for i in range(rows.shape[0]):
                dst_s, dst_e = int(new_offsets[i]), int(new_offsets[i + 1])
                if dst_e > dst_s:
                    new_tokens[dst_s:dst_e] = self.flat_tokens[
                        int(starts[i]) : int(ends[i])
                    ]
            flat_tokens = new_tokens
            doc_offsets = new_offsets
        return ShardedCsrBatch(
            batch_size=int(rows.shape[0]),
            vocab_size=self.vocab_size,
            tiers=tuple(tier.select_rows(rows) for tier in self.tiers),
            flat_tokens=flat_tokens,
            doc_offsets=doc_offsets,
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
        assert embedding_tiers >= 1
        is_uniform_shorthand = True
        tiers: tuple[EmbeddingTierSpec, ...] = (
            EmbeddingTierSpec(
                vocab_size=max(1, vocab_size),
                embedding_dim=1,
                num_shards=embedding_tiers,
            ),
        )
    else:
        assert embedding_tiers
        assert sum(t.vocab_size for t in embedding_tiers) == vocab_size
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
        assert weight_dtype != torch.uint8
        super().__init__()
        specs, num_embeddings, output_dim = _validate_tier_layers(
            tier_layers, embedding_tiers
        )
        self.tier_specs: tuple[EmbeddingTierSpec, ...] = specs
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

    def forward(self, batch: ShardedCsrBatch) -> torch.Tensor:
        assert batch.vocab_size == self._num_embeddings
        assert len(batch.tiers) == len(self.tier_specs)
        parts: list[torch.Tensor] = []
        for weight, tier_batch, spec in zip(
            self.tier_weights, batch.tiers, self.tier_specs, strict=True
        ):
            _validate_tier_batch(weight.device, tier_batch, spec)
            out = F.embedding_bag(
                tier_batch.indices,
                weight,
                tier_batch.offsets,
                mode="sum",
                per_sample_weights=tier_batch.values.to(dtype=weight.dtype),
                include_last_offset=True,
            )
            parts.append(out.view(batch.batch_size, spec.output_dim))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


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
        assert len(tier_scales) == len(embedding_tiers)
        assert len(tier_biases) == len(embedding_tiers)
        super().__init__()
        specs, num_embeddings, output_dim = _validate_tier_layers(
            tier_layers, embedding_tiers
        )
        self.tier_specs: tuple[EmbeddingTierSpec, ...] = specs
        self._num_embeddings = num_embeddings
        self._output_dim = output_dim

        # Validate and clone pre-quantized uint8 buffers into owned contiguous storage.
        tier_modules: list[_QuantizedTier] = []
        for t, (layer, spec) in enumerate(
            zip(tier_layers, self.tier_specs, strict=True)
        ):
            assert layer.dtype == torch.uint8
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
            assert scales.shape == biases.shape == (spec.vocab_size,)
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

    def forward(self, batch: ShardedCsrBatch) -> torch.Tensor:
        assert batch.vocab_size == self._num_embeddings
        assert len(batch.tiers) == len(self.tier_specs)
        device = self.device
        if device.type not in ("cpu", "cuda"):
            raise NotImplementedError(
                f"Quantized uint8 EmbeddingBag is supported on CPU and CUDA only, got {device}."
            )
        parts: list[torch.Tensor] = []
        for tier, tier_batch, spec in zip(
            self.tiers, batch.tiers, self.tier_specs, strict=True
        ):
            _validate_tier_batch(device, tier_batch, spec)
            if tier_batch.values.requires_grad:
                raise RuntimeError(
                    "QuantizedSparseTieredEmbeddingBag does not support autograd."
                )
            if device.type == "cpu":
                out_np = embedding_bag_u8_cpu(
                    tier.qweight.contiguous().numpy(),
                    tier.scales.contiguous().numpy(),
                    tier.biases.contiguous().numpy(),
                    tier_batch.indices.contiguous().numpy(),
                    tier_batch.offsets.contiguous().numpy(),
                    tier_batch.values.contiguous().numpy(),
                )
                out = torch.from_numpy(out_np)
            else:
                out = embedding_bag_u8_cuda(
                    tier.qweight,
                    tier.scales,
                    tier.biases,
                    tier_batch.indices,
                    tier_batch.offsets,
                    tier_batch.values,
                )
            parts.append(out.view(batch.batch_size, spec.output_dim))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class SparseToDenseNetwork(nn.Module):
    """Feedforward projection from :class:`SparseTieredEmbeddingBag` (and optional :class:`SequenceEncoder`) through ReLU MLP layers."""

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
        sequence_encoder: SequenceEncoder | None = None,
    ) -> None:
        super().__init__()
        if not dense_layers:
            raise ValueError("SparseToDenseNetwork requires at least one dense layer.")
        assert not (
            _legacy_embedding_relu
            and (len(embedding_tiers) != 1 or embedding_tiers[0].num_shards != 1)
        )
        assert not (_legacy_embedding_relu and sequence_encoder is not None)

        torch_tier_layers = _as_2d_torch_layers(tier_layers)
        assert (tier_scales is None) == (tier_biases is None)
        assert tier_scales is None or embedding_bag_dtype in (None, torch.uint8)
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
        self.sequence_encoder = sequence_encoder
        dense_torch_layers = _as_2d_torch_layers(dense_layers)
        out_dim = self.embedding_bag.output_dim + (
            sequence_encoder.output_dim if sequence_encoder is not None else 0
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
        if (
            self.sequence_encoder is not None
            and self.sequence_encoder.lookup_table is not None
        ):
            raise RuntimeError(
                "Cannot load weights into SparseToDenseNetwork while sequence_encoder.lookup_table "
                "is populated. Set sequence_encoder.lookup_table = None first."
            )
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
        if self.sequence_encoder is not None:
            params.extend(self.sequence_encoder.fusion_parameters())
        params.extend(self.dense_layers.parameters())
        return params

    def sequence_encoder_parameters(self) -> list[nn.Parameter]:
        """Sequence encoder backbone parameters (empty for pure-BoW models)."""
        if self.sequence_encoder is None:
            return []
        return self.sequence_encoder.encoder_parameters()

    def _shallow_replace(
        self,
        *,
        embedding_bag: TieredEmbeddingBag | None = None,
        sequence_encoder: SequenceEncoder | None = None,
        replace_sequence_encoder: bool = False,
    ) -> SparseToDenseNetwork:
        clone = object.__new__(SparseToDenseNetwork)
        nn.Module.__init__(clone)
        clone._legacy_embedding_relu = self._legacy_embedding_relu
        clone.embedding_bag = (
            self.embedding_bag if embedding_bag is None else embedding_bag
        )
        clone.sequence_encoder = (
            sequence_encoder if replace_sequence_encoder else self.sequence_encoder
        )
        clone.dense_layers = self.dense_layers
        clone.training = self.training
        return clone

    def _with_embedding_bag(
        self, embedding_bag: TieredEmbeddingBag
    ) -> SparseToDenseNetwork:
        new_seq: SequenceEncoder | None = None
        if self.sequence_encoder is not None:
            table = (
                self.sequence_encoder.compute_inference_lookup_table(embedding_bag)
                if embedding_bag.is_quantized and embedding_bag.device.type == "cpu"
                else None
            )
            new_seq = self.sequence_encoder._with_lookup_table(table)
        clone = self._shallow_replace(
            embedding_bag=embedding_bag,
            sequence_encoder=new_seq,
            replace_sequence_encoder=True,
        )
        if embedding_bag.is_quantized:
            clone.eval()
        return clone

    def with_sequence_lookup_table(self) -> SparseToDenseNetwork:
        """Return a shallow copy in eval mode with ``sequence_encoder.lookup_table`` precomputed."""
        if self.sequence_encoder is None:
            return self._shallow_replace()
        table = self.sequence_encoder.compute_inference_lookup_table(self.embedding_bag)
        clone = self._shallow_replace(
            sequence_encoder=self.sequence_encoder._with_lookup_table(table),
            replace_sequence_encoder=True,
        )
        clone.eval()
        return clone

    def without_sequence_lookup_table(self) -> SparseToDenseNetwork:
        """Return a shallow copy with ``sequence_encoder.lookup_table`` cleared."""
        if self.sequence_encoder is None:
            return self._shallow_replace()
        return self._shallow_replace(
            sequence_encoder=self.sequence_encoder._with_lookup_table(None),
            replace_sequence_encoder=True,
        )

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
        if self.sequence_encoder is not None:
            dims[-1] = (
                f"{dims[-1]} + SequenceEncoder({self.sequence_encoder.state_dim}d->{self.sequence_encoder.output_dim})"
            )
        dims.extend(str(int(layer.shape[0])) for layer in self.dense_layers)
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
        if self.sequence_encoder is not None:
            if batch.flat_tokens is None or batch.doc_offsets is None:
                raise ValueError(
                    "Hybrid SparseToDenseNetwork requires flat_tokens and doc_offsets on ShardedCsrBatch."
                )
            z_seq = self.sequence_encoder.forward_ragged(
                batch.flat_tokens,
                batch.doc_offsets,
                self.embedding_bag,
                native_featurizer=native_featurizer,
            )
            hidden = torch.cat([hidden, z_seq.to(dtype=target_dtype)], dim=-1)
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
    assert arr.ndim == 1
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
    assert all(layer.ndim == 2 for layer in out)
    return out


def _validate_tier_layers(
    tier_layers: Sequence[torch.Tensor],
    embedding_tiers: Sequence[EmbeddingTierSpec],
) -> tuple[tuple[EmbeddingTierSpec, ...], int, int]:
    assert embedding_tiers and len(tier_layers) == len(embedding_tiers)
    specs = tuple(embedding_tiers)
    for layer, spec in zip(tier_layers, specs, strict=True):
        assert layer.shape == (spec.embedding_dim, spec.vocab_size)
    return (
        specs,
        sum(s.vocab_size for s in specs),
        sum(s.output_dim for s in specs),
    )


def _validate_tier_batch(
    device: torch.device,
    tier_batch: TierCsrBatch,
    spec: EmbeddingTierSpec,
) -> None:
    assert tier_batch.vocab_size == spec.vocab_size
    assert tier_batch.num_shards == spec.num_shards
    assert tier_batch.device == device
