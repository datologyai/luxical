"""Relational fusion losses that mix several teachers' similarity distributions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from luxical.thermal import ThermalEmbeddingLayout
from luxical.training import remove_diagonal


def _normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    assert total > 0
    assert all(v >= 0 for v in weights.values())
    return {name: weight / total for name, weight in weights.items()}


@dataclass(frozen=True)
class DistillationConfig:
    fusion: Literal["similarity", "probability", "confidence", "specialist"] = (
        "similarity"
    )
    teacher_temperature: float = 0.1
    student_temperature: float = 0.1
    thermal_temperatures: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.fusion not in ("similarity", "probability", "confidence", "specialist"):
            raise ValueError(f"Unknown fusion: {self.fusion}")
        if any(
            not math.isfinite(value) or value <= 0
            for value in (
                self.teacher_temperature,
                self.student_temperature,
                *self.thermal_temperatures,
            )
        ):
            raise ValueError("Temperatures must be finite and positive.")


def multi_teacher_loss(
    student: torch.Tensor,
    embeddings: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    config: DistillationConfig,
) -> torch.Tensor:
    """Distill relations without assuming aligned teacher coordinate systems."""
    priors = _normalize_weights(weights)
    if set(embeddings) != set(priors):
        raise ValueError("Teacher names and weight names must match exactly.")
    active = {name: weight for name, weight in priors.items() if weight > 0}
    with torch.no_grad():
        teachers = [
            remove_diagonal(
                F.normalize(teacher.float(), dim=-1)
                @ F.normalize(teacher.float(), dim=-1).T
            )
            for teacher in (embeddings[name] for name in active)
        ]
    temperatures = config.thermal_temperatures or (config.student_temperature,)
    layout = ThermalEmbeddingLayout(temperatures, student.shape[-1])
    losses = []
    for band_index, band in enumerate(layout.split(student)):
        temperature = temperatures[band_index]
        teacher_temperature = (
            temperature if config.thermal_temperatures else config.teacher_temperature
        )
        teacher_probabilities = [
            F.softmax(gram / teacher_temperature, dim=-1) for gram in teachers
        ]
        if config.fusion == "similarity":
            target = F.softmax(
                torch.stack(
                    [weight * gram for weight, gram in zip(active.values(), teachers)]
                ).sum(0)
                / teacher_temperature,
                dim=-1,
            )
        elif config.fusion == "probability":
            target = torch.stack(
                [
                    weight * probability
                    for weight, probability in zip(
                        active.values(), teacher_probabilities
                    )
                ]
            ).sum(0)
        elif config.fusion == "confidence":
            entropies = torch.stack(
                [
                    -(probability * probability.clamp_min(1e-12).log()).sum(-1)
                    for probability in teacher_probabilities
                ]
            )
            confidence = F.softmax(-entropies, dim=0)
            confidence = (
                confidence * confidence.new_tensor(list(active.values()))[:, None]
            )
            confidence = confidence / confidence.sum(0, keepdim=True).clamp_min(1e-12)
            target = (confidence[:, :, None] * torch.stack(teacher_probabilities)).sum(
                0
            )
        elif config.fusion == "specialist":
            if len(temperatures) < len(active):
                raise ValueError(
                    "Specialist fusion needs at least one embedding band per active teacher."
                )
            target = teacher_probabilities[band_index % len(active)]
        else:
            raise ValueError(f"Unknown fusion: {config.fusion}")
        logits = remove_diagonal(band @ band.T) / temperature
        losses.append(
            F.kl_div(F.log_softmax(logits, dim=-1), target, reduction="batchmean")
            * temperature**2
        )
    return torch.stack(losses).mean()
