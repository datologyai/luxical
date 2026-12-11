from __future__ import annotations

from typing import Literal

import pytest
import torch
import torch.nn.functional as F

from projects.multi_teacher_distillation_example.methods.gram_matching import (
    multi_teacher_gram_loss,
)
from projects.multi_teacher_distillation_example.methods.neighbor_mining import (
    mine_multi_teacher_neighbors,
)
from projects.multi_teacher_distillation_example.methods.pca_targets import (
    multi_teacher_targets,
)
from projects.multi_teacher_distillation_example.methods.relational_fusion import (
    DistillationConfig,
    multi_teacher_loss,
)
from luxical.training import ensemble_teacher_embeddings

Fusion = Literal["similarity", "probability", "confidence", "specialist"]


def teachers() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(17)
    return {
        name: torch.randn(31, width, generator=generator)
        for name, width in (("a", 7), ("b", 4), ("c", 3), ("d", 2))
    }


@pytest.mark.parametrize(
    "fusion", ["similarity", "probability", "confidence", "specialist"]
)
def test_four_teacher_loss_is_finite_and_detaches_teachers(fusion: Fusion) -> None:
    embeddings = {name: value.requires_grad_() for name, value in teachers().items()}
    student = torch.randn(31, 16, requires_grad=True)
    config = DistillationConfig(
        fusion=fusion, thermal_temperatures=(0.05, 0.1, 0.2, 0.4)
    )
    loss = multi_teacher_loss(
        student, embeddings, dict.fromkeys(embeddings, 1.0), config
    )
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert all(value.grad is None for value in embeddings.values())


@pytest.mark.parametrize("whiten", [False, True])
def test_multi_teacher_pca_matches_svd_geometry(whiten: bool) -> None:
    embeddings = {name: value.requires_grad_() for name, value in teachers().items()}
    weights = {"b": 0.1, "d": 0.2, "c": 0.2, "a": 0.5}
    output_dim = 5
    actual = multi_teacher_targets(embeddings, output_dim, weights, whiten=whiten)
    joint = torch.cat(
        [
            F.normalize(embeddings[name].detach().double(), dim=-1) * weight**0.5
            for name, weight in weights.items()
        ],
        dim=-1,
    )
    centered = joint - joint.mean(dim=0, keepdim=True)
    vectors, singular_values, _ = torch.linalg.svd(centered, full_matrices=False)
    reference = vectors[:, :output_dim]
    if not whiten:
        reference = reference * singular_values[:output_dim]
    reference = F.normalize(reference, dim=-1).float()
    torch.testing.assert_close(
        actual @ actual.T, reference @ reference.T, atol=2e-5, rtol=2e-5
    )
    assert not actual.requires_grad


def test_single_teacher_and_zero_weight_exclusion() -> None:
    embeddings = teachers()
    student = torch.randn(31, 8)
    one = multi_teacher_loss(
        student, {"a": embeddings["a"]}, {"a": 1}, DistillationConfig()
    )
    zero = multi_teacher_loss(
        student,
        {"a": embeddings["a"], "b": embeddings["b"]},
        {"a": 1, "b": 0},
        DistillationConfig(),
    )
    torch.testing.assert_close(one, zero)
    joint = ensemble_teacher_embeddings(embeddings, dict.fromkeys(embeddings, 1))
    assert (
        multi_teacher_gram_loss(joint, embeddings, dict.fromkeys(embeddings, 1)).item()
        < 1e-12
    )
    neighbors = mine_multi_teacher_neighbors(embeddings, neighbors_per_view=2)
    assert neighbors.shape == (31, 8)
    assert (neighbors != torch.arange(31)[:, None]).all()


def test_prefix_views_append_neighbor_columns_after_full_views() -> None:
    embeddings = teachers()
    full = mine_multi_teacher_neighbors(embeddings, neighbors_per_view=2)
    # Width 7 matches teacher "a" itself, so only the width-3 prefix adds a view.
    prefixed = mine_multi_teacher_neighbors(
        embeddings, prefix_dims={"a": (3, 7)}, neighbors_per_view=2
    )
    prefix_only = mine_multi_teacher_neighbors(
        {"a3": embeddings["a"][:, :3]}, neighbors_per_view=2
    )
    torch.testing.assert_close(prefixed, torch.cat([full, prefix_only], dim=1))
    with pytest.raises(ValueError, match="Prefix"):
        mine_multi_teacher_neighbors(embeddings, prefix_dims={"missing": (2,)})
    with pytest.raises(ValueError, match="Prefix"):
        mine_multi_teacher_neighbors(embeddings, prefix_dims={"a": (0,)})
