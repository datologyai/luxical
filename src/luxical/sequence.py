"""Bidirectional gated linear-recurrence sequence encoder with tied n-gram embeddings and document-query pooling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from luxical._native import NativeFeaturizer, sequence_encoder_cpu
from luxical._triton_sequence import (
    triton_scaled_layernorm,
    triton_sequence_scan_and_pool,
)
from luxical.sparse_to_dense import (
    EmbeddingTierSpec,
    SparseTieredEmbeddingBag,
    dequantize_rows_asymmetric_u8,
    quantize_rows_asymmetric_u8,
    tier_index_ranges,
)

DEFAULT_MIN_HALF_LIFE = 4.0
DEFAULT_MAX_HALF_LIFE = 512.0
DEFAULT_LOOKUP_TABLE_CHUNK_SIZE = 16_384
_EMPTY_NGRAM_TOKEN = np.uint32(0xFFFFFFFF)
_FNV_OFFSET_BASIS_U64 = np.uint64(14_695_981_039_346_656_037)
_FNV_OFFSET_BASIS_I64 = int(_FNV_OFFSET_BASIS_U64.view(np.int64))
_FNV_PRIME_U64 = np.uint64(1_099_511_628_211)
_FNV_PRIME_I64 = 1_099_511_628_211
_MASK_NEG_INF = -1e9
_INIT_ORDER_WEIGHTS = (1.0, 0.5, 0.5, 0.35, 0.35)
_ORDER_WEIGHT_DECAY = 0.7


def _init_order_weights(max_order: int) -> list[float]:
    return [
        _INIT_ORDER_WEIGHTS[i]
        if i < len(_INIT_ORDER_WEIGHTS)
        else _INIT_ORDER_WEIGHTS[-1]
        * (_ORDER_WEIGHT_DECAY ** (i - len(_INIT_ORDER_WEIGHTS) + 1))
        for i in range(max_order)
    ]


@dataclass(frozen=True)
class SequenceEncoderConfig:
    """Configuration for :class:`SequenceEncoder`.

    Note: The fused CUDA Triton scan kernel holds the full ``state_dim`` state vector in a
    single CTA (``BLOCK_D <= 512``) so document-query pooling reductions stay intra-CTA.
    Setting ``state_dim > 512`` falls back to sequential PyTorch and will be substantially
    slower on GPU.
    """

    token_dim: int = 256
    state_dim: int = 256
    max_ngram_order: int = 5
    max_tokens: int | None = 1024
    max_vocab_size: int = 0
    output_scale_init: float = 1.0

    def __post_init__(self) -> None:
        if self.token_dim < 1:
            raise ValueError(f"token_dim must be >= 1, got {self.token_dim}")
        if self.state_dim < 1:
            raise ValueError(f"state_dim must be >= 1, got {self.state_dim}")
        if self.max_ngram_order < 1:
            raise ValueError(
                f"max_ngram_order must be >= 1, got {self.max_ngram_order}"
            )
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1 or None, got {self.max_tokens}")
        if self.max_vocab_size < 0:
            raise ValueError(f"max_vocab_size must be >= 0, got {self.max_vocab_size}")


@dataclass(frozen=True)
class SequenceLookupTable:
    """Precomputed per-row asymmetric ``uint8`` lookup table (``5*D + 2`` columns) for fast CPU inference."""

    qtable: NDArray[np.uint8]
    scales: NDArray[np.float32]
    biases: NDArray[np.float32]
    proj_bias: NDArray[np.float32]
    oov_row: NDArray[np.float32]
    unigram_vidx: NDArray[np.int32]


def make_multitimescale_gate_bias(
    dim: int,
    *,
    min_half_life: float = DEFAULT_MIN_HALF_LIFE,
    max_half_life: float = DEFAULT_MAX_HALF_LIFE,
) -> torch.Tensor:
    """Initialize signed gate biases for log-spaced half-lives in `[min_half_life, max_half_life]`."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    half_lives = torch.exp(
        torch.linspace(
            math.log(min_half_life),
            math.log(max_half_life),
            steps=dim,
            dtype=torch.float32,
        )
    )
    target_a = torch.pow(2.0, -1.0 / half_lives).clamp(min=1e-4, max=0.999)
    return torch.atanh(target_a)


def _pack_ragged_tokens(
    flat_tokens: NDArray[np.uint32],
    doc_offsets: NDArray[np.int64],
    *,
    max_tokens: int | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ragged `(flat_tokens, doc_offsets)` into prefix-truncated padded `[B, L]` tensors."""
    num_docs = len(doc_offsets) - 1
    if num_docs <= 0:
        return (
            torch.zeros((0, 0), dtype=torch.int64, device=device),
            torch.zeros((0,), dtype=torch.int64, device=device),
        )
    raw_lengths = np.diff(doc_offsets)
    capped_lengths = (
        np.minimum(raw_lengths, max_tokens) if max_tokens is not None else raw_lengths
    )
    max_len = int(capped_lengths.max())
    if max_len == 0:
        return (
            torch.zeros((num_docs, 1), dtype=torch.int64, device=device),
            torch.zeros((num_docs,), dtype=torch.int64, device=device),
        )
    padded = np.zeros((num_docs, max_len), dtype=np.int64)
    for i in range(num_docs):
        length = int(capped_lengths[i])
        if length > 0:
            start = int(doc_offsets[i])
            padded[i, :length] = flat_tokens[start : start + length]
    return (
        torch.from_numpy(padded).to(device=device),
        torch.from_numpy(np.ascontiguousarray(capped_lengths, dtype=np.int64)).to(
            device=device
        ),
    )


class TiedNgramEmbedder(nn.Module):
    """Maps token sequences to Pre-Sum Static LN vectors tied to Luxical's tiered n-gram table."""

    idf_norm: torch.Tensor
    unigram_vidx: torch.Tensor
    ho_hashes: torch.Tensor
    ho_vidx: torch.Tensor
    vocab_tokens: torch.Tensor
    ngram_orders: torch.Tensor
    _tier_bounds: torch.Tensor

    def __init__(
        self,
        *,
        vocab_size: int,
        token_dim: int,
        vocabulary_ngrams: NDArray[np.integer[Any]],
        idf_values: NDArray[np.float32],
        tier_specs: Sequence[EmbeddingTierSpec],
        max_ngram_order: int = 5,
        max_vocab_size: int = 0,
        init_seed: int = 0,
    ) -> None:
        super().__init__()
        if max_ngram_order < 1:
            raise ValueError(f"max_ngram_order must be >= 1, got {max_ngram_order}")
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")

        vocab_u32 = np.asarray(vocabulary_ngrams, dtype=np.uint32)
        if vocab_u32.ndim != 2:
            raise ValueError(f"vocabulary_ngrams must be 2D, got {vocab_u32.shape}")
        total_vocab, width = vocab_u32.shape
        eff_max_order = min(max_ngram_order, width)

        self.vocab_size = int(vocab_size)
        self.token_dim = int(token_dim)
        self.max_ngram_order = int(eff_max_order)
        self.max_vocab_size = int(max_vocab_size)
        self.total_vocab = int(total_vocab)
        self.min_vidx = (
            max(0, total_vocab - max_vocab_size) if max_vocab_size > 0 else 0
        )

        ranges = tier_index_ranges(tier_specs)
        self.tier_ranges = ranges
        self.register_buffer(
            "_tier_bounds",
            torch.tensor(
                [v for low, high in ranges for v in (low, high)], dtype=torch.int32
            ),
            persistent=False,
        )
        gen = torch.Generator(device="cpu").manual_seed(init_seed + 409)
        tier_projs = nn.ModuleList()
        for spec in tier_specs:
            proj = nn.Linear(int(spec.embedding_dim), token_dim, bias=False)
            with torch.no_grad():
                proj.weight.normal_(
                    mean=0.0,
                    std=1.0 / math.sqrt(int(spec.embedding_dim)),
                    generator=gen,
                )
            tier_projs.append(proj)
        self.tier_projs = tier_projs

        self.oov_emb = nn.Parameter(torch.zeros(token_dim, dtype=torch.float32))
        self.order_weights = nn.Parameter(
            torch.tensor(_init_order_weights(eff_max_order), dtype=torch.float32)
        )
        self.emb_norm = nn.LayerNorm(token_dim)

        orders = np.sum(vocab_u32 != _EMPTY_NGRAM_TOKEN, axis=1).astype(np.int64)
        self.register_buffer(
            "ngram_orders",
            torch.from_numpy(np.ascontiguousarray(orders, dtype=np.int64)),
            persistent=False,
        )

        idf_arr = np.asarray(idf_values, dtype=np.float32)
        idf_mean = float(np.mean(idf_arr)) if idf_arr.size > 0 else 1.0
        idf_norm = idf_arr / max(idf_mean, 1e-6)
        self.register_buffer(
            "idf_norm",
            torch.from_numpy(np.ascontiguousarray(idf_norm, dtype=np.float32)),
            persistent=False,
        )

        self._ho_order_bounds: tuple[tuple[int, int], ...] = ()
        self._ho_max_buckets: tuple[int, ...] = ()
        self._build_lookup_tables(vocab_u32, width)

    def _order_rows(
        self, vocab_u32: NDArray[np.uint32], width: int, order: int
    ) -> NDArray[np.intp]:
        if self.max_ngram_order < order or width < order:
            return np.empty(0, dtype=np.intp)
        mask = np.all(vocab_u32[:, :order] < self.vocab_size, axis=1)
        if width > order:
            mask &= vocab_u32[:, order] == _EMPTY_NGRAM_TOKEN
        rows = np.nonzero(mask)[0]
        if self.min_vidx > 0:
            rows = rows[rows >= self.min_vidx]
        return rows

    @staticmethod
    def _fnv1a_hash_order_np(
        vocab_u32: NDArray[np.uint32], rows: NDArray[np.intp], order: int
    ) -> NDArray[np.int64]:
        h = np.full(rows.shape[0], _FNV_OFFSET_BASIS_U64, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for col in range(order):
                h = (h ^ vocab_u32[rows, col].astype(np.uint64)) * _FNV_PRIME_U64
        return np.ascontiguousarray(h.view(np.int64), dtype=np.int64)

    def _build_lookup_tables(self, vocab_u32: NDArray[np.uint32], width: int) -> None:
        # Order 1 (unigrams): O(1) lookup table [vocab_size] -> global vocab_idx or -1.
        unigram_vidx = np.full(self.vocab_size, -1, dtype=np.int32)
        u_rows = self._order_rows(vocab_u32, width, 1)
        if u_rows.size > 0:
            unigram_vidx[vocab_u32[u_rows, 0]] = u_rows.astype(np.int32)
        self.register_buffer(
            "unigram_vidx", torch.from_numpy(unigram_vidx), persistent=False
        )

        # Orders 2..=max_order: packed sorted 64-bit FNV-1a hash slices + exact token table.
        hash_parts: list[NDArray[np.int64]] = []
        vidx_parts: list[NDArray[np.int32]] = []
        bounds: list[tuple[int, int]] = []
        max_buckets: list[int] = []
        cursor = 0
        for order in range(2, self.max_ngram_order + 1):
            rows = self._order_rows(vocab_u32, width, order)
            if rows.size > 0:
                raw_hashes = self._fnv1a_hash_order_np(vocab_u32, rows, order)
                sort_idx = np.argsort(raw_hashes)
                sorted_hashes = np.ascontiguousarray(
                    raw_hashes[sort_idx], dtype=np.int64
                )
                sorted_vidx = np.ascontiguousarray(rows[sort_idx], dtype=np.int32)
                hash_parts.append(sorted_hashes)
                vidx_parts.append(sorted_vidx)
                bounds.append((cursor, cursor + int(rows.size)))
                max_buckets.append(self._max_hash_run(sorted_hashes))
                cursor += int(rows.size)
            else:
                bounds.append((cursor, cursor))
                max_buckets.append(1)

        ho_hashes = (
            np.concatenate(hash_parts) if hash_parts else np.empty(0, dtype=np.int64)
        )
        ho_vidx = (
            np.concatenate(vidx_parts) if vidx_parts else np.empty(0, dtype=np.int32)
        )
        vocab_tokens = (
            np.ascontiguousarray(vocab_u32[:, : self.max_ngram_order], dtype=np.int32)
            if self.max_ngram_order >= 2 and ho_hashes.size > 0
            else np.empty((0, 0), dtype=np.int32)
        )
        self.register_buffer("ho_hashes", torch.from_numpy(ho_hashes), persistent=False)
        self.register_buffer("ho_vidx", torch.from_numpy(ho_vidx), persistent=False)
        self.register_buffer(
            "vocab_tokens", torch.from_numpy(vocab_tokens), persistent=False
        )
        self._ho_order_bounds = tuple(bounds)
        self._ho_max_buckets = tuple(max_buckets)

    @staticmethod
    def _max_hash_run(sorted_hashes: NDArray[np.int64]) -> int:
        if sorted_hashes.size <= 1:
            return 1
        eq = sorted_hashes[1:] == sorted_hashes[:-1]
        if not np.any(eq):
            return 1
        max_run = 1
        cur = 1
        for same in eq:
            if same:
                cur += 1
                if cur > max_run:
                    max_run = cur
            else:
                cur = 1
        return max_run

    def _lookup_all_orders_tensor(
        self,
        token_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return `[max_order, B, L]` int32 global vocab indices (or `-1`) directly."""
        bsz, seq_len = token_ids.shape
        in_vocab = mask & (token_ids >= 0) & (token_ids < self.vocab_size)
        safe_ids = token_ids.clamp(0, self.vocab_size - 1)
        vidxs = torch.full(
            (self.max_ngram_order, bsz, seq_len),
            -1,
            dtype=torch.int32,
            device=token_ids.device,
        )
        vidxs[0] = torch.where(in_vocab, self.unigram_vidx[safe_ids], -1)

        if self.max_ngram_order < 2 or seq_len < 2 or self.ho_hashes.numel() == 0:
            return vidxs

        safe_i32 = safe_ids.to(torch.int32)
        safe_i64 = safe_ids.to(torch.int64)
        # Incremental 64-bit FNV-1a in two's-complement int64 matches Rust/NumPy uint64 bit-for-bit.
        h = (safe_i64 ^ _FNV_OFFSET_BASIS_I64) * _FNV_PRIME_I64
        valid = in_vocab
        for order in range(2, self.max_ngram_order + 1):
            if seq_len < order:
                break
            win_len = seq_len - order + 1
            valid = valid[:, :-1] & in_vocab[:, order - 1 :]
            h = (h[:, :-1] ^ safe_i64[:, order - 1 :]) * _FNV_PRIME_I64

            start, end = self._ho_order_bounds[order - 2]
            if start == end:
                continue
            order_hashes = self.ho_hashes[start:end]
            order_vidx = self.ho_vidx[start:end]
            n = end - start
            idx = torch.searchsorted(order_hashes, h)
            out = torch.full(h.shape, -1, dtype=torch.int32, device=token_ids.device)
            for offset in range(self._ho_max_buckets[order - 2]):
                probe = (idx + offset).clamp(max=n - 1)
                cand_vidx = order_vidx[probe]
                hit = (out < 0) & (order_hashes[probe] == h) & valid
                for col in range(order):
                    hit = hit & (
                        self.vocab_tokens[cand_vidx, col]
                        == safe_i32[:, col : col + win_len]
                    )
                out = torch.where(hit, cand_vidx, out)
            vidxs[order - 1, :, order - 1 :] = out

        return vidxs

    def lookup_all_orders(
        self,
        token_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Return list of `[B, L]` global vocab indices (or `-1`) for orders `1..max_order`."""
        return list(self._lookup_all_orders_tensor(token_ids, mask).unbind(0))

    def forward(
        self,
        token_ids: torch.Tensor,
        mask: torch.Tensor,
        tier_weights: Sequence[torch.Tensor] | SparseTieredEmbeddingBag,
    ) -> torch.Tensor:
        bsz, seq_len = token_ids.shape
        bt = bsz * seq_len
        out_dtype = (
            torch.get_autocast_dtype("cuda")
            if token_ids.is_cuda and torch.is_autocast_enabled("cuda")
            else self.emb_norm.weight.dtype
        )
        vidxs = self._lookup_all_orders_tensor(token_ids, mask)
        ow = self.order_weights.to(dtype=out_dtype)

        # Pre-Sum Static LN: gather matched (order, b, t) hits once, sort in int32
        # so tier partitioning needs 1 small searchsorted transfer instead of K GPU syncs
        # and embedding gather/backward are L2-coalesced.
        all_vidx = vidxs.reshape(-1)
        hit_pos = torch.nonzero(all_vidx >= 0, as_tuple=False).squeeze(-1)

        x_flat = torch.zeros(
            (bt, self.token_dim), device=token_ids.device, dtype=out_dtype
        )
        if hit_pos.numel() > 0:
            hit_vidx = all_vidx[hit_pos]
            sorted_vidx, sort_idx = torch.sort(hit_vidx)
            sorted_pos = hit_pos[sort_idx]
            sorted_order = torch.div(sorted_pos, bt, rounding_mode="floor")
            sorted_bt = sorted_pos - sorted_order * bt

            split_pts = torch.searchsorted(sorted_vidx, self._tier_bounds).tolist()

            # Compute order weights once via matmul (avoids 500k-way atomicAdd on [5] in bwd).
            ow_all = torch.matmul(
                F.one_hot(sorted_order, num_classes=self.max_ngram_order).to(
                    dtype=out_dtype
                ),
                ow,
            )
            scale_all = self.idf_norm[sorted_vidx].to(dtype=out_dtype) * ow_all

            is_u8_bag = (
                isinstance(tier_weights, SparseTieredEmbeddingBag)
                and tier_weights.is_quantized
            )
            for k, ((low_k, _high_k), proj) in enumerate(
                zip(self.tier_ranges, self.tier_projs, strict=True)
            ):
                start_k = int(split_pts[2 * k])
                end_k = int(split_pts[2 * k + 1])
                if start_k >= end_k:
                    continue
                assert isinstance(proj, nn.Linear)
                local_ids = sorted_vidx[start_k:end_k] - low_k
                if is_u8_bag:
                    assert isinstance(tier_weights, SparseTieredEmbeddingBag)
                    q_rows = F.embedding(local_ids, tier_weights.tier_qweights[k])
                    s_rows = tier_weights.tier_scales[k][local_ids]
                    b_rows = tier_weights.tier_biases[k][local_ids]
                    raw = (
                        q_rows.float()
                        .mul(s_rows.unsqueeze(-1))
                        .add(b_rows.unsqueeze(-1))
                    )
                else:
                    w_tier = (
                        tier_weights.tier_weights[k]
                        if isinstance(tier_weights, SparseTieredEmbeddingBag)
                        else tier_weights[k]
                    )
                    raw = F.embedding(local_ids, w_tier)
                projected = proj(raw.to(dtype=out_dtype)).to(dtype=out_dtype)
                tier_ln = triton_scaled_layernorm(
                    projected,
                    scale_all[start_k:end_k],
                    self.emb_norm.weight,
                    self.emb_norm.bias,
                    self.emb_norm.eps,
                )
                x_flat.index_add_(0, sorted_bt[start_k:end_k], tier_ln)

        oov_pos = torch.nonzero(
            (mask & (vidxs[0] < 0)).reshape(-1), as_tuple=False
        ).squeeze(-1)
        oov_ln = self.emb_norm(self.oov_emb.to(dtype=out_dtype)).to(dtype=out_dtype)
        x_flat.index_add_(
            0,
            oov_pos,
            oov_ln.unsqueeze(0).expand(oov_pos.shape[0], -1),
        )

        return x_flat.view(bsz, seq_len, self.token_dim)


class SequenceEncoder(nn.Module):
    """Bidirectional gated linear-recurrence sequence encoder with tied n-gram embeddings and document-query pooling."""

    def __init__(
        self,
        *,
        config: SequenceEncoderConfig,
        vocab_size: int,
        vocabulary_ngrams: NDArray[np.integer[Any]],
        idf_values: NDArray[np.float32],
        tier_specs: Sequence[EmbeddingTierSpec],
        init_seed: int = 0,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = int(vocab_size)
        self.token_dim = int(config.token_dim)
        self.state_dim = int(config.state_dim)
        self.output_dim = 2 * self.state_dim
        self.max_tokens = config.max_tokens

        self.tied_embedder = TiedNgramEmbedder(
            vocab_size=vocab_size,
            token_dim=config.token_dim,
            vocabulary_ngrams=vocabulary_ngrams,
            idf_values=idf_values,
            tier_specs=tier_specs,
            max_ngram_order=config.max_ngram_order,
            max_vocab_size=config.max_vocab_size,
            init_seed=init_seed,
        )

        self.proj_fwd = nn.Linear(self.token_dim, 2 * self.state_dim, bias=True)
        self.proj_bwd = nn.Linear(self.token_dim, 2 * self.state_dim, bias=True)
        self.write_gate_fwd = nn.Linear(self.token_dim, 1, bias=True)
        self.write_gate_bwd = nn.Linear(self.token_dim, 1, bias=True)
        self.q_doc_proj = nn.Linear(self.token_dim, self.state_dim, bias=False)

        self.seq_norm = nn.LayerNorm(self.output_dim)
        self.seq_scale = nn.Parameter(
            torch.tensor(float(config.output_scale_init), dtype=torch.float32)
        )

        with torch.no_grad():
            gate_bias = make_multitimescale_gate_bias(self.state_dim)
            self.proj_fwd.bias[: self.state_dim].copy_(gate_bias)
            nn.init.zeros_(self.proj_fwd.bias[self.state_dim :])
            self.proj_bwd.bias[: self.state_dim].copy_(gate_bias)
            nn.init.zeros_(self.proj_bwd.bias[self.state_dim :])

        self.lookup_table: SequenceLookupTable | None = None

    @property
    def max_ngram_order(self) -> int:
        return self.tied_embedder.max_ngram_order

    def _with_lookup_table(
        self, lookup_table: SequenceLookupTable | None
    ) -> SequenceEncoder:
        """Return a shallow view sharing all submodules/parameters with a different ``lookup_table``."""
        clone = object.__new__(SequenceEncoder)
        nn.Module.__init__(clone)
        clone.config = self.config
        clone.vocab_size = self.vocab_size
        clone.token_dim = self.token_dim
        clone.state_dim = self.state_dim
        clone.output_dim = self.output_dim
        clone.max_tokens = self.max_tokens
        clone.tied_embedder = self.tied_embedder
        clone.proj_fwd = self.proj_fwd
        clone.proj_bwd = self.proj_bwd
        clone.write_gate_fwd = self.write_gate_fwd
        clone.write_gate_bwd = self.write_gate_bwd
        clone.q_doc_proj = self.q_doc_proj
        clone.seq_norm = self.seq_norm
        clone.seq_scale = self.seq_scale
        clone.lookup_table = lookup_table
        clone.training = self.training
        return clone

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["lookup_table"] = None
        return state

    def train(self, mode: bool = True) -> SequenceEncoder:
        if mode and self.lookup_table is not None:
            raise RuntimeError(
                "Cannot switch SequenceEncoder to training mode while lookup_table is populated. "
                "Set sequence_encoder.lookup_table = None (or use model.without_sequence_lookup_table()), "
                "or load with load_model(..., build_sequence_lookup_table=False)."
            )
        return super().train(mode)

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
        if self.lookup_table is not None:
            raise RuntimeError(
                "Cannot load weights into SequenceEncoder while lookup_table is populated. "
                "Set sequence_encoder.lookup_table = None first."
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

    def encoder_parameters(self) -> list[nn.Parameter]:
        """Sequence encoder backbone parameters (excludes fusion `seq_norm` / `seq_scale`)."""
        params: list[nn.Parameter] = []
        params.extend(self.tied_embedder.parameters())
        params.extend(self.proj_fwd.parameters())
        params.extend(self.proj_bwd.parameters())
        params.extend(self.write_gate_fwd.parameters())
        params.extend(self.write_gate_bwd.parameters())
        params.extend(self.q_doc_proj.parameters())
        return params

    def fusion_parameters(self) -> list[nn.Parameter]:
        """Fusion normalization and scale parameters."""
        return [*self.seq_norm.parameters(), self.seq_scale]

    def _normalize_output(self, u_seq: torch.Tensor) -> torch.Tensor:
        normed = self.seq_norm(u_seq.to(dtype=self.seq_norm.weight.dtype))
        return self.seq_scale.to(dtype=normed.dtype) * F.normalize(normed, dim=-1)

    @torch.no_grad()
    def compute_inference_lookup_table(
        self,
        embedding_bag: SparseTieredEmbeddingBag,
        *,
        chunk_size: int = DEFAULT_LOOKUP_TABLE_CHUNK_SIZE,
    ) -> SequenceLookupTable:
        """Precompute an asymmetric ``uint8`` CPU inference lookup table from tied tier embeddings and encoder projections."""
        te = self.tied_embedder
        d = self.state_dim
        row_width = 5 * d + 2
        total_vocab = te.total_vocab
        min_vidx = te.min_vidx
        kept_rows = total_vocab - min_vidx

        w_all = torch.cat(
            [
                self.proj_fwd.weight.detach().to(device="cpu", dtype=torch.float32),
                self.write_gate_fwd.weight.detach().to(
                    device="cpu", dtype=torch.float32
                ),
                self.proj_bwd.weight.detach().to(device="cpu", dtype=torch.float32),
                self.write_gate_bwd.weight.detach().to(
                    device="cpu", dtype=torch.float32
                ),
                self.q_doc_proj.weight.detach().to(device="cpu", dtype=torch.float32),
            ],
            dim=0,
        )  # [5*D + 2, tok_dim]
        proj_bias = torch.cat(
            [
                self.proj_fwd.bias.detach().to(device="cpu", dtype=torch.float32),
                self.write_gate_fwd.bias.detach().to(device="cpu", dtype=torch.float32),
                self.proj_bwd.bias.detach().to(device="cpu", dtype=torch.float32),
                self.write_gate_bwd.bias.detach().to(device="cpu", dtype=torch.float32),
            ],
            dim=0,
        )  # [4*D + 2]

        ln_w = te.emb_norm.weight.detach().to(device="cpu", dtype=torch.float32)
        ln_b = te.emb_norm.bias.detach().to(device="cpu", dtype=torch.float32)
        ln_eps = float(te.emb_norm.eps)

        oov_ln = F.layer_norm(
            te.oov_emb.detach().to(device="cpu", dtype=torch.float32).unsqueeze(0),
            (self.token_dim,),
            ln_w,
            ln_b,
            eps=ln_eps,
        )
        oov_row = F.linear(oov_ln, w_all).squeeze(0)  # [5*D + 2]

        orders = te.ngram_orders.detach().cpu().numpy()
        order_w = (
            te.order_weights.detach().to(device="cpu", dtype=torch.float32).numpy()
        )
        idf_norm = te.idf_norm.detach().to(device="cpu", dtype=torch.float32).numpy()
        row_scale_np = np.zeros(total_vocab, dtype=np.float32)
        for order_idx in range(1, te.max_ngram_order + 1):
            row_scale_np[orders == order_idx] = order_w[order_idx - 1]
        row_scale_np *= idf_norm
        row_scale = torch.from_numpy(row_scale_np)

        w_all_t = w_all.t().contiguous()
        qtable = np.empty((kept_rows, row_width), dtype=np.uint8)
        scales = np.empty(kept_rows, dtype=np.float32)
        biases = np.empty(kept_rows, dtype=np.float32)

        # Reuse scratch buffers across chunks to avoid repeated >128KB mmap/munmap page faults.
        v_buf = torch.empty((chunk_size, self.token_dim), dtype=torch.float32)
        folded_buf = torch.empty((chunk_size, row_width), dtype=torch.float32)

        is_bag_u8 = embedding_bag.is_quantized
        for k, ((low_k, high_k), proj) in enumerate(
            zip(te.tier_ranges, te.tier_projs, strict=True)
        ):
            assert isinstance(proj, nn.Linear)
            g_start = max(low_k, min_vidx)
            if g_start >= high_k:
                continue
            proj_w_t = (
                proj.weight.detach()
                .to(device="cpu", dtype=torch.float32)
                .t()
                .contiguous()
            )
            local_start = g_start - low_k
            local_end = high_k - low_k
            for c0 in range(local_start, local_end, chunk_size):
                c1 = min(c0 + chunk_size, local_end)
                n_chunk = c1 - c0
                g0 = low_k + c0
                g1 = low_k + c1
                if is_bag_u8:
                    raw = dequantize_rows_asymmetric_u8(
                        embedding_bag.tier_qweights[k][c0:c1].to(device="cpu"),
                        embedding_bag.tier_scales[k][c0:c1].to(device="cpu"),
                        embedding_bag.tier_biases[k][c0:c1].to(device="cpu"),
                    )
                else:
                    raw = (
                        embedding_bag.tier_weights[k][c0:c1]
                        .detach()
                        .to(device="cpu", dtype=torch.float32)
                    )
                v = torch.mm(raw, proj_w_t, out=v_buf[:n_chunk])
                v.mul_(row_scale[g0:g1].unsqueeze(1))
                v_ln = F.layer_norm(v, (self.token_dim,), ln_w, ln_b, eps=ln_eps)
                folded = torch.mm(v_ln, w_all_t, out=folded_buf[:n_chunk])
                dst0 = g0 - min_vidx
                dst1 = g1 - min_vidx
                q_chunk, sc_chunk, bi_chunk = quantize_rows_asymmetric_u8(folded)
                qtable[dst0:dst1] = q_chunk.numpy()
                scales[dst0:dst1] = sc_chunk.numpy()
                biases[dst0:dst1] = bi_chunk.numpy()

        return SequenceLookupTable(
            qtable=np.ascontiguousarray(qtable, dtype=np.uint8),
            scales=np.ascontiguousarray(scales, dtype=np.float32),
            biases=np.ascontiguousarray(biases, dtype=np.float32),
            proj_bias=np.ascontiguousarray(proj_bias.numpy(), dtype=np.float32),
            oov_row=np.ascontiguousarray(oov_row.numpy(), dtype=np.float32),
            unigram_vidx=np.ascontiguousarray(
                te.unigram_vidx.detach().cpu().numpy(), dtype=np.int32
            ),
        )

    def forward_padded(
        self,
        token_ids: torch.Tensor,
        lengths: torch.Tensor,
        tier_weights: Sequence[torch.Tensor] | SparseTieredEmbeddingBag,
    ) -> torch.Tensor:
        """Exact PyTorch (+ lazy Triton on CUDA) forward returning normalized `[B, 2*D]`."""
        bsz, seq_len = token_ids.shape
        if bsz == 0 or seq_len == 0:
            zeros = torch.zeros(
                (bsz, self.output_dim),
                device=token_ids.device,
                dtype=self.seq_norm.weight.dtype,
            )
            return self._normalize_output(zeros)

        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1)

        # TiedNgramEmbedder guarantees padded (~mask) positions are exact zeros.
        x = self.tied_embedder(token_ids, mask, tier_weights)
        x_proj = (
            x
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.to(dtype=self.proj_fwd.weight.dtype)
        )

        # Single Tensor-Core-aligned [4*D + 2 + pad] GEMM avoids cuBLAS M=2
        # starvation on the 2-column write-gate backward pass and reads x once.
        d = self.state_dim
        raw_out = 4 * d + 2
        pad_cols = (16 - (raw_out % 16)) % 16
        w_parts: list[torch.Tensor] = [
            self.proj_fwd.weight,
            self.proj_bwd.weight,
            self.write_gate_fwd.weight,
            self.write_gate_bwd.weight,
        ]
        b_parts: list[torch.Tensor] = [
            self.proj_fwd.bias,
            self.proj_bwd.bias,
            self.write_gate_fwd.bias,
            self.write_gate_bwd.bias,
        ]
        if pad_cols > 0:
            w_parts.append(self.proj_fwd.weight.new_zeros((pad_cols, self.token_dim)))
            b_parts.append(self.proj_fwd.bias.new_zeros((pad_cols,)))
        w_all = torch.cat(w_parts, dim=0)
        b_all = torch.cat(b_parts, dim=0)
        proj_packed = F.linear(x_proj, w_all, b_all)
        # Exact x_mean DocQueryPool query fused directly into the bidirectional scan.
        doc_len = lengths.clamp(min=1).unsqueeze(-1).float()
        x_mean = x.sum(dim=1, dtype=torch.float32) / doc_len
        q_doc = F.normalize(
            self.q_doc_proj(x_mean.to(dtype=self.q_doc_proj.weight.dtype)).float(),
            dim=-1,
        ) / math.sqrt(d)

        u_cat = triton_sequence_scan_and_pool(proj_packed, None, q_doc, lengths, d)
        return self._normalize_output(u_cat)

    def forward_ragged(
        self,
        flat_tokens: NDArray[np.uint32],
        doc_offsets: NDArray[np.int64],
        embedding_bag: SparseTieredEmbeddingBag,
        *,
        native_featurizer: NativeFeaturizer | None = None,
    ) -> torch.Tensor:
        """Run sequence encoding from ragged CPU token arrays, using the Rust kernel when ``lookup_table`` is built."""
        device = embedding_bag.device
        table = self.lookup_table
        if (
            table is not None
            and device.type == "cpu"
            and not self.training
            and not torch.is_grad_enabled()
            and (native_featurizer is not None or self.max_ngram_order == 1)
        ):
            u_np = sequence_encoder_cpu(
                native_featurizer,
                np.ascontiguousarray(flat_tokens, dtype=np.uint32),
                np.ascontiguousarray(doc_offsets, dtype=np.int64),
                table.unigram_vidx,
                table.qtable,
                table.scales,
                table.biases,
                table.proj_bias,
                table.oov_row,
                self.state_dim,
                self.max_ngram_order,
                self.max_tokens,
                0,
                self.tied_embedder.total_vocab,
            )
            return self._normalize_output(torch.from_numpy(u_np))

        token_ids, lengths = _pack_ragged_tokens(
            flat_tokens,
            doc_offsets,
            max_tokens=self.max_tokens,
            device=device,
        )
        return self.forward_padded(token_ids, lengths, embedding_bag)
