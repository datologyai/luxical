"""Divide an embedding into chunks trained at different temperatures.

These chunks are called bands. Each learns similarities from the same teacher
embeddings, but with its own distillation temperature. Lower temperatures focus
on the closest matches in a batch; higher temperatures spread weight across
more matches. Use bands individually or combine them with weights to control
how much each contributes to similarity scores.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from luxical.misc_utils import l2_normalize


@dataclass(frozen=True)
class ThermalBand:
    index: int
    temperature: float
    start: int
    stop: int

    @property
    def span(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class ThermalEmbeddingLayout:
    """Record the size and training temperature of each embedding band.

    Bands occupy equal-sized, consecutive chunks of the embedding. For example,
    temperatures=(0.01, 0.1) with embedding_dim=8 describes two four-coordinate
    bands, trained at temperatures 0.01 and 0.1 respectively.
    """

    temperatures: tuple[float, ...]
    embedding_dim: int

    def __post_init__(self) -> None:
        if not self.temperatures or any(
            not math.isfinite(value) or value <= 0 for value in self.temperatures
        ):
            raise ValueError(
                "Thermal temperatures must be non-empty, finite and positive."
            )
        if self.embedding_dim <= 0 or self.embedding_dim % self.num_bands:
            raise ValueError(
                "Embedding dimension must be positive and divisible by the number of bands."
            )

    @property
    def num_bands(self) -> int:
        return len(self.temperatures)

    @property
    def band_dim(self) -> int:
        return self.embedding_dim // self.num_bands

    @property
    def bands(self) -> tuple[ThermalBand, ...]:
        return tuple(
            ThermalBand(
                index, temperature, index * self.band_dim, (index + 1) * self.band_dim
            )
            for index, temperature in enumerate(self.temperatures)
        )

    def validate_embeddings(self, embeddings: torch.Tensor) -> None:
        if embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected embeddings with final dimension {self.embedding_dim}, "
                f"got shape {tuple(embeddings.shape)}."
            )

    def band_embeddings(
        self, embeddings: torch.Tensor, index: int, *, normalize: bool = True
    ) -> torch.Tensor:
        """Extract one band, giving it unit L2 norm unless normalize is False."""
        self.validate_embeddings(embeddings)
        selected = embeddings[..., self.bands[index].span]
        return l2_normalize(selected, dim=-1) if normalize else selected

    def split(
        self, embeddings: torch.Tensor, *, normalize: bool = True
    ) -> tuple[torch.Tensor, ...]:
        """Return the bands in order, optionally normalizing each to unit L2 norm."""
        self.validate_embeddings(embeddings)
        chunks = embeddings.unflatten(-1, (self.num_bands, self.band_dim))
        if normalize:
            chunks = l2_normalize(chunks, dim=-1)
        return chunks.unbind(dim=-2)


def combine_thermal_bands(
    embeddings: torch.Tensor,
    num_bands: int,
    *,
    bands: Sequence[int] | None = None,
    weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Combine embedding bands with a chosen contribution to similarity scores.

    Split the last dimension into num_bands equal chunks. Use all bands by
    default, or choose their order with bands. Weights follow that order and
    default to equal contributions. For example, weights=[1, 3] makes the dot
    product of two results 25% of the first band's cosine similarity plus 75%
    of the second's.

    Each band is L2-normalized (mapping zero-norm bands to the uniform unit
    vector) and scaled by sqrt(weight / total_weight), so the combined result
    always has unit L2 norm.
    """
    chunks = embeddings.unflatten(-1, (num_bands, -1))
    if bands is not None:
        chunks = chunks[..., list(bands), :]
    selected_count = chunks.shape[-2]
    if selected_count == 0:
        raise ValueError("Choose at least one thermal band.")
    values = (1.0,) * selected_count if weights is None else tuple(weights)
    total = sum(values)
    if (
        len(values) != selected_count
        or any(not math.isfinite(value) or value < 0 for value in values)
        or not math.isfinite(total)
        or total <= 0
    ):
        raise ValueError(
            "Provide one finite, non-negative weight per band, with a positive sum."
        )
    scales = embeddings.new_tensor([math.sqrt(value / total) for value in values])
    normalized = l2_normalize(chunks, dim=-1)
    return (normalized * scales[:, None]).flatten(-2)
