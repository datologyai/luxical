from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from luxical.training import ensemble_teacher_embeddings


def teachers() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(17)
    return {
        name: torch.randn(31, width, generator=generator)
        for name, width in (("a", 7), ("b", 4), ("c", 3), ("d", 2))
    }


def test_arbitrary_width_mixture_has_exact_weighted_cosines() -> None:
    embeddings = teachers()
    weights = {"d": 1.0, "b": 2.0, "a": 7.0, "c": 0.0}
    joint = ensemble_teacher_embeddings(embeddings, weights)
    expected = sum(
        weight
        / 10
        * (
            F.normalize(embeddings[name], dim=-1)
            @ F.normalize(embeddings[name], dim=-1).T
        )
        for name, weight in weights.items()
    )
    torch.testing.assert_close(joint @ joint.T, expected)
    torch.testing.assert_close(joint.norm(dim=-1), torch.ones(31))


@pytest.mark.parametrize("weights", [{}, {"a": 0}, {"a": -1}, {"a": float("nan")}])
def test_invalid_weights_fail(weights: dict[str, float]) -> None:
    named_teachers = {name: torch.ones(2, 3) for name in weights}
    with pytest.raises(AssertionError):
        ensemble_teacher_embeddings(named_teachers, weights)


def test_teacher_names_must_match_weights() -> None:
    embeddings = teachers()
    with pytest.raises(AssertionError):
        ensemble_teacher_embeddings(embeddings, {"a": 1})
