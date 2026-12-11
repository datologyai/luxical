"""Treat two views of the same document as explicit positives."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def paired_document_loss(
    first: torch.Tensor, second: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Make matching training-document halves explicit positives in both directions."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Pair temperature must be finite and positive.")
    logits = F.normalize(first, dim=-1) @ F.normalize(second, dim=-1).T / temperature
    labels = torch.arange(len(first), device=first.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
