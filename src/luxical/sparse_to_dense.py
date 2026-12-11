"""Sparse-to-dense neural projection for TF-IDF document vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from luxical.misc_utils import l2_normalize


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


@numba.njit(parallel=True, nogil=True)
def _shard_csr_tiers(
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
    values: NDArray[np.float32],
    tier_lows: NDArray[np.int64],
    tier_shards: NDArray[np.int64],
    tier_bag_starts: NDArray[np.int64],
    tier_offset_starts: NDArray[np.int64],
) -> tuple[
    NDArray[np.int64], NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]
]:
    """Partition a ``B``-row CSR matrix across ``T >= 1`` tiers and per-tier modulo shards.

    Runs an ``O(nnz)`` parallel counting sort across document rows without any
    ``O(nnz log nnz)`` sort: rows are counted in parallel, a tiny ``O(B * T)``
    prefix scan assigns each ``(row, tier)`` slice in the packed output buffers,
    and each row then scatters its own nonzeros into disjoint ``(tier, shard)``
    bags in parallel.
    """
    batch_size = indptr.shape[0] - 1
    num_tiers = tier_lows.shape[0]
    total_bags = tier_bag_starts[num_tiers]
    nnz = indices.shape[0]

    # Allocate flat output buffers across all tiers and handle the 0-row edge case.
    flat_indices = np.empty(nnz, dtype=np.int64)
    flat_values = np.empty(nnz, dtype=np.float32)
    flat_offsets = np.empty(tier_offset_starts[num_tiers], dtype=np.int64)
    if batch_size == 0:
        for t in range(num_tiers):
            flat_offsets[tier_offset_starts[t]] = 0
        return (
            flat_indices,
            flat_values,
            flat_offsets,
            np.zeros(num_tiers + 1, np.int64),
        )

    # 1. Parallel per-row histogram: map each active column to its tier ``t`` and
    #    modulo shard ``local_idx % s_t``, counting hits per (row, tier) and (row, bag).
    row_bag_counts = np.zeros((batch_size, total_bags), dtype=np.int64)
    row_tier_counts = np.zeros((batch_size, num_tiers), dtype=np.int64)
    for row in numba.prange(batch_size):
        for p in range(indptr[row], indptr[row + 1]):
            idx = indices[p]
            t = 0
            while idx < tier_lows[t]:
                t += 1
            local_idx = idx - tier_lows[t]
            s_t = tier_shards[t]
            shard = local_idx % s_t if s_t > 1 else 0
            row_tier_counts[row, t] += 1
            row_bag_counts[row, tier_bag_starts[t] + shard] += 1

    # 2. Prefix sum across rows within each tier so every (row, tier) pair gets
    #    a disjoint write offset inside tier ``t``'s packed output slice.
    row_tier_bases = np.empty((batch_size, num_tiers), dtype=np.int64)
    tier_nnz_starts = np.zeros(num_tiers + 1, dtype=np.int64)
    for t in range(num_tiers):
        flat_offsets[tier_offset_starts[t]] = 0
        acc = 0
        for row in range(batch_size):
            row_tier_bases[row, t] = acc
            acc += row_tier_counts[row, t]
        tier_nnz_starts[t + 1] = tier_nnz_starts[t] + acc

    # 3. Parallel per-row scatter: compute per-shard write cursors and bag end
    #    offsets for ``row``, then scatter each (local_idx, value) pair in place.
    for row in numba.prange(batch_size):
        heads = np.empty(total_bags, dtype=np.int64)
        for t in range(num_tiers):
            s_t = tier_shards[t]
            bag_base = tier_bag_starts[t]
            off_base = tier_offset_starts[t] + row * s_t
            global_start = tier_nnz_starts[t]
            local_running = row_tier_bases[row, t]
            for shard in range(s_t):
                b = bag_base + shard
                heads[b] = global_start + local_running
                local_running += row_bag_counts[row, b]
                flat_offsets[off_base + shard + 1] = local_running

        for p in range(indptr[row], indptr[row + 1]):
            idx = indices[p]
            t = 0
            while idx < tier_lows[t]:
                t += 1
            local_idx = idx - tier_lows[t]
            s_t = tier_shards[t]
            b = tier_bag_starts[t] + (local_idx % s_t if s_t > 1 else 0)
            pos = heads[b]
            heads[b] = pos + 1
            flat_indices[pos] = local_idx
            flat_values[pos] = values[p]

    return flat_indices, flat_values, flat_offsets, tier_nnz_starts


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

    # 1. Normalize ``embedding_tiers`` (either a shard count ``int`` or tier specs)
    #    and take the zero-copy fast path when ``T == 1`` and ``num_shards == 1``.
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

    # 2. Build tier column thresholds and packed buffer offsets for the Numba kernel.
    num_tiers = len(tiers)
    tier_lows = np.array(
        [low for low, _ in tier_index_ranges(tiers)] if vocab_size > 0 else [0],
        dtype=np.int64,
    )
    tier_shards = np.array([t.num_shards for t in tiers], dtype=np.int64)
    tier_bag_starts = np.zeros(num_tiers + 1, dtype=np.int64)
    tier_offset_starts = np.zeros(num_tiers + 1, dtype=np.int64)
    for t, tier in enumerate(tiers):
        tier_bag_starts[t + 1] = tier_bag_starts[t] + tier.num_shards
        tier_offset_starts[t + 1] = (
            tier_offset_starts[t] + batch_size * tier.num_shards + 1
        )

    # 3. Validate CSR column bounds on CPU and run single-pass parallel sharding.
    indptr_np = tfidf_tensor.crow_indices().to(dtype=torch.long).numpy()
    indices_np = tfidf_tensor.col_indices().to(dtype=torch.long).numpy()
    values_np = tfidf_tensor.values().to(dtype=torch.float32).numpy()
    if indices_np.size > 0 and (
        int(indices_np.min()) < 0 or int(indices_np.max()) >= vocab_size
    ):
        raise ValueError("CSR column indices out of vocabulary bounds.")

    flat_idx, flat_val, flat_off, tier_nnz_starts = _shard_csr_tiers(
        indptr_np,
        indices_np,
        values_np,
        tier_lows,
        tier_shards,
        tier_bag_starts,
        tier_offset_starts,
    )

    # 4. Slice the packed output arrays into one zero-copy ``TierCsrBatch`` view per tier.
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


class SparseTieredEmbeddingBag(nn.Module):
    """Frequency-tiered, modulo-sharded ``EmbeddingBag`` mapping ``V`` sparse features to ``D_0`` dims.

    ``SparseTieredEmbeddingBag`` is the linear Layer-0 projection of a Luxical network,
    generalizing a standard ``nn.EmbeddingBag`` along two orthogonal axes (with an
    ordinary un-tiered, unsharded embedding bag represented uniformly as ``T = 1``
    tier with ``num_shards = 1``):

    1. **Frequency tiering (across ``T >= 1`` contiguous rank slices):**
       Luxical stores ``vocabulary_ngrams`` in ascending corpus-frequency order
       (column ``V - 1`` is most frequent; column ``0`` is rarest). ``tier_specs``
       partitions ``[0, V)`` from the top down into ``T`` contiguous slices
       ``[low_t, high_t)``, assigning each tier ``t`` its own per-ngram embedding
       width ``d_t`` and shard count ``s_t``. Frequent, polysemous head n-grams can
       thus carry wider vectors ``d_0`` while rare tail octaves step ``d_t`` down
       sublinearly without starving head capacity or bloating checkpoint size.

    2. **Modulo sharding (within each tier ``t``):**
       Within tier ``t`` of size ``v_t``, local index ``local_idx = idx - low_t``
       routes to shard ``k = local_idx % s_t``, sums in ``R^{d_t}``, and concatenates
       the ``s_t`` shard sums into an ``(s_t * d_t)``-wide slice. Algebraically,
       this is a block-sparse ``(s_t * d_t, v_t)`` matrix where ``(s_t - 1) / s_t``
       of each column is structurally zero and omitted from storage—decoupling
       per-ngram parameter count (``d_t``) from Layer-0 output width
       (``D_0 = sum_t s_t * d_t``) so hundreds of active n-grams in a document do
       not collide in a narrow vector before the first ReLU layer. Because indices
       within each tier are sorted by frequency, ``local_idx % s_t`` spreads
       frequency ranks evenly across shards.

    At runtime, :func:`shard_csr` pre-partitions ``B`` documents on CPU in a single
    parallel pass into one :class:`TierCsrBatch` per tier, each containing
    ``B * s_t`` document-major bags (``bag_id = row * s_t + shard``). One
    ``F.embedding_bag`` call per tier produces shape ``(B * s_t, d_t)``, reshaped
    zero-copy via ``.view(B, s_t * d_t)`` and concatenated across tiers into
    ``(B, D_0)``.

    Worked example (``V = 10``, ``T = 2`` tiers, ``D_0 = 24``)::

        tier_specs = (
            EmbeddingTierSpec(vocab_size=4, embedding_dim=6, num_shards=2),  # Tier 0: cols [6, 10) -> 2 * 6 = 12d
            EmbeddingTierSpec(vocab_size=6, embedding_dim=4, num_shards=3),  # Tier 1: cols [0,  6) -> 3 * 4 = 12d
        )

        Suppose document row ``r`` has active global CSR columns [2, 7, 9]:
          - col 7 -> Tier 0 (low_0 = 6): local_idx = 1, shard = 1 % 2 = 1 -> bag (2*r + 1), summed in R^6 -> cols [6:12]
          - col 9 -> Tier 0 (low_0 = 6): local_idx = 3, shard = 3 % 2 = 1 -> bag (2*r + 1), summed in R^6 -> cols [6:12]
          - col 2 -> Tier 1 (low_1 = 0): local_idx = 2, shard = 2 % 3 = 2 -> bag (3*r + 2), summed in R^4 -> cols [20:24]
        Output row ``r`` has width D_0 = 12 + 12 = 24, with unhit shards zero-filled.
    """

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
