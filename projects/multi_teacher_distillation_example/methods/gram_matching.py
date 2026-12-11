"""Match a student's pairwise similarities to an ensembled teacher's gram matrix."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from luxical.training import ensemble_teacher_embeddings


def multi_teacher_gram_loss(
    student: torch.Tensor,
    teachers: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
) -> torch.Tensor:
    """Match absolute teacher similarities, including non-neighbor relations."""
    with torch.no_grad():
        joint = ensemble_teacher_embeddings(teachers, weights)
        target = joint @ joint.T
    normalized = F.normalize(student, dim=-1)
    return F.mse_loss(normalized @ normalized.T, target)
