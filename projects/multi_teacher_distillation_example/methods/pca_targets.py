"""Project an ensembled teacher down with PCA so a narrower student can match it."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from luxical.training import ensemble_teacher_embeddings

COVARIANCE_EPSILON = 1e-8


def multi_teacher_targets(
    teachers: Mapping[str, torch.Tensor],
    output_dim: int,
    weights: Mapping[str, float],
    *,
    whiten: bool = False,
) -> torch.Tensor:
    """Fit normalized PCA targets from weighted, normalized training teachers.

    Concatenation keeps every teacher's independent coordinate system intact.
    Fit once on training documents only, then index targets by training document.
    Whitening rescales principal components before the final row normalization.
    """
    with torch.no_grad():
        joint = ensemble_teacher_embeddings(teachers, weights)
        if len(joint) < 2:
            raise ValueError("Teacher targets require at least two training rows.")
        if not 1 <= output_dim <= joint.shape[1]:
            raise ValueError("Target width must fit the joint teacher coordinates.")
        centered = joint - joint.mean(dim=0, keepdim=True)
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        coordinates = centered @ eigenvectors[:, -output_dim:]
        if whiten:
            coordinates = (
                coordinates
                * eigenvalues[-output_dim:].clamp_min(COVARIANCE_EPSILON).rsqrt()
            )
        targets = F.normalize(coordinates, dim=-1)
    return targets
