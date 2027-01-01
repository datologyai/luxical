from __future__ import annotations

import json
import logging
import math
from typing import TYPE_CHECKING, Any, NamedTuple, Sequence, TypeVar

import numpy as np
import torch
from numpy.typing import NDArray

from luxical.lexical_features import LexicalFeatureExtractor
from luxical.model import LuxicalEmbeddingModel
from luxical.sequence import SequenceEncoder, SequenceEncoderConfig
from luxical.sparse_to_dense import EmbeddingTierSpec, SparseToDenseNetwork
from luxical.thermal import ThermalEmbeddingLayout
from luxical.tokenization import ArrowTokenizer

if TYPE_CHECKING:
    from luxical.ngrams import NgramSummary

logger = logging.getLogger(__name__)
T_Token = TypeVar("T_Token", bound=np.integer[Any])

# Variance-balanced per-ngram expected L2 norm at step 0 (calibrated for AdamW at lr ~ 1e-3).
DEFAULT_EMBEDDING_INIT_NORM: float = 0.02


class VocabularySelectionConfig(NamedTuple):
    min_ngram_count: int = 1
    max_vocab_size: int = 1_000_000


def fit_tiers_to_vocab_size(
    tiers: Sequence[EmbeddingTierSpec], vocab_size: int
) -> tuple[EmbeddingTierSpec, ...]:
    """Fit most-frequent-first ``tiers`` to ``vocab_size`` by trimming rarest tail tiers first."""
    if vocab_size < 1 or not tiers:
        raise ValueError("vocab_size must be >= 1 and tiers must be non-empty.")
    capacity = sum(t.vocab_size for t in tiers)
    if vocab_size > capacity:
        raise ValueError(
            f"vocab_size ({vocab_size}) exceeds tier capacity ({capacity})."
        )
    if vocab_size == capacity:
        return tuple(tiers)
    fitted: list[EmbeddingTierSpec] = []
    remaining = vocab_size
    for tier in tiers:
        if remaining <= 0:
            break
        take = min(remaining, tier.vocab_size)
        fitted.append(EmbeddingTierSpec(take, tier.embedding_dim, tier.num_shards))
        remaining -= take
    return tuple(fitted)


def octave_embedding_tiers(
    vocab_size: int,
    *,
    head_vocab_size: int = 32_000,
    head_dim: int = 480,
    head_shards: int = 1,
    dim_decay: float = 0.82,
    dim_multiple: int = 16,
    min_dim: int = 96,
    target_octave_output_dim: int = 1,
    step_dim: int | None = None,
) -> tuple[EmbeddingTierSpec, ...]:
    """Construct Zipf-octave frequency-tiered specs ordered most-frequent first.

    By default, per-tier vector width decays geometrically by ``dim_decay`` per
    doubling octave (rounded to multiples of ``dim_multiple`` and floored at
    ``min_dim``), matching the sublinear Luxical 2.0 tier schedule. Passing
    ``step_dim`` selects a legacy linear per-octave step instead.
    """
    if (
        vocab_size < 1
        or head_vocab_size < 1
        or min_dim < 1
        or head_dim < min_dim
        or head_shards < 1
        or dim_multiple < 1
        or not (0.0 < dim_decay <= 1.0)
        or (step_dim is not None and step_dim < 0)
        or target_octave_output_dim < 1
    ):
        raise ValueError("Invalid octave_embedding_tiers parameters.")
    head_take = min(vocab_size, head_vocab_size)
    tiers = [EmbeddingTierSpec(head_take, head_dim, head_shards)]
    remaining = vocab_size - head_take
    width, octave = head_vocab_size, 1
    while remaining > 0:
        take = min(remaining, width)
        if step_dim is not None:
            raw_dim = head_dim - octave * step_dim
        else:
            raw_dim = (
                round(head_dim * (dim_decay**octave) / dim_multiple) * dim_multiple
            )
        dim = max(min_dim, raw_dim)
        shards = max(1, round(target_octave_output_dim / dim))
        tiers.append(EmbeddingTierSpec(take, dim, shards))
        remaining -= take
        width *= 2
        octave += 1
    return tuple(tiers)


def select_vocabulary_from_ngram_summary(
    *,
    ngram_summary: NgramSummary[T_Token],
    config: VocabularySelectionConfig = VocabularySelectionConfig(),
) -> tuple[NDArray[T_Token], NDArray[np.int64]]:
    logger.info("Selecting Luxical vocabulary from ngram summary.")
    is_above_threshold = ngram_summary.approximate_counts >= config.min_ngram_count
    fraction_above_threshold = is_above_threshold.mean()
    num_above_threshold = int(is_above_threshold.sum())
    vocabulary_size = min(config.max_vocab_size, num_above_threshold)
    if vocabulary_size <= 0:
        raise ValueError(
            f"No ngrams met min_ngram_count={config.min_ngram_count} "
            f"(max_vocab_size={config.max_vocab_size})."
        )
    kept_counts = ngram_summary.approximate_counts[-vocabulary_size:]
    kept_ngrams = ngram_summary.ngrams[-vocabulary_size:]
    logger.info(
        f"There are {num_above_threshold:,d} ngrams ({fraction_above_threshold:.2%}) "
        f"with approximate count >= {config.min_ngram_count:,}. "
        f"Max vocabulary size is {config.max_vocab_size:,d}, yielding {vocabulary_size:,d} ngrams."
    )
    return kept_ngrams, kept_counts


def initialize_dense_network(
    *,
    input_dim: int,
    mlp_dims: Sequence[int],
    embedding_dim: int | None = None,
    num_embedding_shards: int = 1,
    embedding_tiers: Sequence[EmbeddingTierSpec] | None = None,
    sequence_encoder: SequenceEncoder | None = None,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> SparseToDenseNetwork:
    if not mlp_dims:
        raise ValueError("mlp_dims must specify at least one dense layer.")
    if (embedding_dim is None) == (embedding_tiers is None):
        raise ValueError("Specify exactly one of embedding_dim or embedding_tiers.")

    if embedding_tiers is not None:
        if num_embedding_shards != 1 or not embedding_tiers:
            raise ValueError(
                "num_embedding_shards cannot be combined with embedding_tiers, and embedding_tiers must be non-empty."
            )
        if sum(t.vocab_size for t in embedding_tiers) != input_dim:
            raise ValueError("Sum of embedding_tiers vocab_size must equal input_dim.")
        tiers = tuple(embedding_tiers)
    else:
        assert embedding_dim is not None
        if embedding_dim < 1 or num_embedding_shards < 1:
            raise ValueError("embedding_dim and num_embedding_shards must be >= 1.")
        tiers = (EmbeddingTierSpec(input_dim, embedding_dim, num_embedding_shards),)

    bag_out_dim = sum(t.output_dim for t in tiers)
    seq_out_dim = sequence_encoder.output_dim if sequence_encoder is not None else 0
    tier_desc = " + ".join(
        f"{t.vocab_size:,d}:({t.num_shards}x{t.embedding_dim}d)" for t in tiers
    )
    bag_params = sum(t.vocab_size * t.embedding_dim for t in tiers)
    all_dims = [bag_out_dim + seq_out_dim, *mlp_dims]
    mlp_params = sum(d_in * d_out for d_in, d_out in zip(all_dims[:-1], all_dims[1:]))
    mlp_desc = " -> ".join(str(d) for d in all_dims)
    logger.info(
        f"Initializing sparse-to-dense network (dtype={dtype}): "
        f"embedding_bag=[{tier_desc}] ({bag_params:,d} params) -> MLP=[{mlp_desc}] ({mlp_params:,d} params)."
    )

    generator = torch.Generator(device=device).manual_seed(seed)
    tier_layers: list[torch.Tensor] = []
    for tier in tiers:
        bound = DEFAULT_EMBEDDING_INIT_NORM * math.sqrt(3.0 / float(tier.embedding_dim))
        layer = torch.empty(
            tier.embedding_dim, tier.vocab_size, dtype=dtype, device=device
        )
        layer.uniform_(-bound, bound, generator=generator)
        tier_layers.append(layer)

    num_dense = len(mlp_dims)
    dense_layers: list[torch.Tensor] = []
    for idx, (d_in, d_out) in enumerate(zip(all_dims[:-1], all_dims[1:])):
        layer = torch.empty(d_out, d_in, dtype=dtype, device=device)
        torch.nn.init.kaiming_uniform_(
            layer,
            generator=generator,
            nonlinearity="relu" if idx < num_dense - 1 else "linear",
        )
        dense_layers.append(layer)

    return SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=tier_layers,
        dense_layers=dense_layers,
        sequence_encoder=sequence_encoder,
    )


def build_model_from_ngram_summary(
    *,
    ngram_summary: NgramSummary[T_Token],
    tokenizer: ArrowTokenizer,
    mlp_dims: Sequence[int],
    embedding_dim: int | None = None,
    num_embedding_shards: int = 1,
    embedding_tiers: Sequence[EmbeddingTierSpec] | None = None,
    vocab_selection_config: VocabularySelectionConfig = VocabularySelectionConfig(),
    dense_layer_init_seed: int = 0,
    use_idf_scaling: bool = True,
    thermal_temperatures: Sequence[float] | None = None,
    sequence_encoder_config: SequenceEncoderConfig | None = None,
) -> LuxicalEmbeddingModel:
    if not mlp_dims:
        raise ValueError("mlp_dims must specify at least one dense layer.")
    if (embedding_dim is None) == (embedding_tiers is None):
        raise ValueError("Specify exactly one of embedding_dim or embedding_tiers.")
    thermal_layout = (
        None
        if thermal_temperatures is None
        else ThermalEmbeddingLayout(tuple(thermal_temperatures), mlp_dims[-1])
    )

    kept_ngrams, ngram_counts = select_vocabulary_from_ngram_summary(
        ngram_summary=ngram_summary, config=vocab_selection_config
    )
    fitted_tiers: tuple[EmbeddingTierSpec, ...] | None = None
    if embedding_tiers is not None:
        fitted_tiers = fit_tiers_to_vocab_size(embedding_tiers, kept_ngrams.shape[0])
        if fitted_tiers != tuple(embedding_tiers):
            logger.info(
                f"Trimmed embedding_tiers to match selected vocabulary of {kept_ngrams.shape[0]:,d} ngrams: {fitted_tiers}."
            )

    if use_idf_scaling:
        idf_values = (np.log(ngram_counts.sum()) - np.log(ngram_counts)).astype(
            np.float32
        )
        logger.info(
            f"Computed pseudo-IDF weights for {len(ngram_counts):,d} ngrams "
            f"(min={idf_values.min():.2f}, max={idf_values.max():.2f})."
        )
    else:
        idf_values = np.ones(len(ngram_counts), dtype=np.float32)
        logger.info(
            f"IDF scaling disabled; using uniform weights for {len(ngram_counts):,d} ngrams."
        )
    lexical_features = LexicalFeatureExtractor.from_vocabulary_ngrams(
        vocabulary_ngrams=kept_ngrams,
        idf_values=idf_values,
    )

    sequence_encoder: SequenceEncoder | None = None
    if sequence_encoder_config is not None:
        if fitted_tiers is not None:
            resolved_tiers = fitted_tiers
        else:
            assert embedding_dim is not None
            resolved_tiers = (
                EmbeddingTierSpec(
                    kept_ngrams.shape[0], embedding_dim, num_embedding_shards
                ),
            )
        # Infer tokenizer vocabulary upper bound (max token id + 1) for unigram table sizing.
        tok_data = json.loads(tokenizer.to_str())
        tok_vocab = tok_data.get("model", {}).get("vocab", {})
        max_id = -1
        if isinstance(tok_vocab, dict) and tok_vocab:
            max_id = max(int(v) for v in tok_vocab.values())
        elif isinstance(tok_vocab, list) and tok_vocab:
            max_id = len(tok_vocab) - 1
        for added in tok_data.get("added_tokens", []):
            if isinstance(added, dict) and isinstance(added.get("id"), int):
                max_id = max(max_id, int(added["id"]))
        tok_vocab_size = max(1, max_id + 1)

        sequence_encoder = SequenceEncoder(
            config=sequence_encoder_config,
            vocab_size=tok_vocab_size,
            vocabulary_ngrams=lexical_features.vocabulary_ngrams,
            idf_values=lexical_features.idf_values,
            tier_specs=resolved_tiers,
            init_seed=dense_layer_init_seed,
        )

    dense = initialize_dense_network(
        input_dim=kept_ngrams.shape[0],
        mlp_dims=mlp_dims,
        embedding_dim=embedding_dim,
        num_embedding_shards=num_embedding_shards,
        embedding_tiers=fitted_tiers,
        sequence_encoder=sequence_encoder,
        seed=dense_layer_init_seed,
    )
    if thermal_layout is not None:
        logger.info(
            f"Configured thermal layout across {thermal_layout.num_bands} bands "
            f"(width={thermal_layout.band_dim}d/band, temperatures={thermal_layout.temperatures})."
        )
    return LuxicalEmbeddingModel(
        tokenizer=tokenizer,
        lexical_feature_extractor=lexical_features,
        dense_projector=dense,
        thermal_layout=thermal_layout,
    )
