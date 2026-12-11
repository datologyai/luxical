import pytest
import torch
import torch.nn.functional as F

from luxical.thermal import ThermalEmbeddingLayout
from luxical.training import (
    contrastive_distillation_loss,
    cosine_lr_schedule,
    distillation_loss,
    remove_diagonal,
    thermal_contrastive_distillation_loss,
    wsd_lr_schedule,
)
from tests.testing_utils import create_test_model


def test_wsd_lr_schedule() -> None:
    """Test warmup-stable-decay learning rate schedule."""
    total_steps = 1000
    num_warmup = 100
    num_decay = 200

    # Test warmup phase
    assert wsd_lr_schedule(0, total_steps, num_warmup, num_decay) == 0.0
    assert wsd_lr_schedule(50, total_steps, num_warmup, num_decay) == 0.5
    assert wsd_lr_schedule(100, total_steps, num_warmup, num_decay) == 1.0

    # Test stable phase
    assert wsd_lr_schedule(500, total_steps, num_warmup, num_decay) == 1.0
    assert wsd_lr_schedule(799, total_steps, num_warmup, num_decay) == 1.0

    # Test decay phase (starts at step 800 = 1000 - 200)
    assert wsd_lr_schedule(800, total_steps, num_warmup, num_decay) == 1.0
    assert wsd_lr_schedule(900, total_steps, num_warmup, num_decay) == 0.5
    assert wsd_lr_schedule(1000, total_steps, num_warmup, num_decay) == 0.0


def test_cosine_lr_schedule() -> None:
    """Test linear warmup followed by cosine decay to zero."""
    total_steps = 1000
    num_warmup = 100

    assert cosine_lr_schedule(0, total_steps, num_warmup) == 0.0
    assert cosine_lr_schedule(50, total_steps, num_warmup) == 0.5
    assert cosine_lr_schedule(100, total_steps, num_warmup) == 1.0
    assert cosine_lr_schedule(550, total_steps, num_warmup) == pytest.approx(0.5)
    assert cosine_lr_schedule(1000, total_steps, num_warmup) == pytest.approx(0.0)
    assert cosine_lr_schedule(200, total_steps, num_warmup) < 1.0


def test_remove_diagonal() -> None:
    """Test diagonal removal from square matrices."""
    # 3x3 matrix
    x = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.float32)

    result = remove_diagonal(x)

    # Should be 3x2 matrix with diagonal removed
    expected = torch.tensor([[2, 3], [4, 6], [7, 8]], dtype=torch.float32)

    torch.testing.assert_close(result, expected)
    assert result.shape == (3, 2)


def test_contrastive_distillation_loss() -> None:
    """Test contrastive distillation loss computation."""
    batch_size = 4
    embedding_dim = 8

    # Create some normalized embeddings, which will make this numerically stable
    rng = torch.Generator()
    rng.manual_seed(0)
    student_emb = torch.randn(batch_size, embedding_dim, generator=rng)
    student_emb = torch.nn.functional.normalize(student_emb, dim=1)
    teacher_emb = torch.randn(batch_size, embedding_dim, generator=rng)
    teacher_emb = torch.nn.functional.normalize(teacher_emb, dim=1)

    # Test that loss is a non-negative scalar
    loss = contrastive_distillation_loss(
        student_embedding_batch=student_emb,
        teacher_embedding_batch=teacher_emb,
        loss_temperature=1.0,
    )
    assert loss.dim() == 0
    assert loss.item() >= 0  # KL divergence is non-negative

    # Test that identical embeddings give zero loss
    identical_loss = contrastive_distillation_loss(
        student_embedding_batch=teacher_emb,
        teacher_embedding_batch=teacher_emb,
        loss_temperature=1.0,
    )
    torch.testing.assert_close(identical_loss, torch.tensor(0.0))


@pytest.mark.parametrize("temperatures", [(0.1,), (0.03, 0.2), (0.01, 0.1, 1.0)])
def test_thermal_loss_and_gradients_match_per_band_standard_losses(
    temperatures: tuple[float, ...],
) -> None:
    generator = torch.Generator().manual_seed(42)
    band_dim = 4
    layout = ThermalEmbeddingLayout(temperatures, band_dim * len(temperatures))
    student = torch.randn(
        6, layout.embedding_dim, generator=generator, requires_grad=True
    )
    teacher = torch.randn(6, 7, generator=generator, requires_grad=True)
    norm_teacher = F.normalize(teacher, dim=-1)
    expected = torch.stack(
        [
            contrastive_distillation_loss(band, norm_teacher, temperature)
            for band, temperature in zip(
                layout.split(student, normalize=True), temperatures, strict=True
            )
        ]
    ).mean()
    actual = thermal_contrastive_distillation_loss(student, teacher, layout)
    torch.testing.assert_close(actual, expected)
    expected_gradients = torch.autograd.grad(expected, (student, teacher))
    actual_gradients = torch.autograd.grad(actual, (student, teacher))
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_thermal_loss_is_invariant_to_teacher_rotation() -> None:
    generator = torch.Generator().manual_seed(42)
    student = F.normalize(torch.randn(6, 2, 4, generator=generator), dim=-1).flatten(-2)
    teacher = F.normalize(torch.randn(6, 7, generator=generator), dim=-1)
    rotation, _ = torch.linalg.qr(torch.randn(7, 7, generator=generator))
    layout = ThermalEmbeddingLayout((0.03, 0.2), 8)
    expected = thermal_contrastive_distillation_loss(student, teacher, layout)
    rotated = thermal_contrastive_distillation_loss(student, teacher @ rotation, layout)
    torch.testing.assert_close(rotated, expected)


def test_thermal_loss_has_gradients_in_every_band() -> None:
    generator = torch.Generator().manual_seed(42)
    student = torch.randn(6, 8, generator=generator, requires_grad=True)
    layout = ThermalEmbeddingLayout((0.01, 0.1), 8)
    normalized_student = torch.cat(layout.split(student), dim=-1)
    teacher = F.normalize(torch.randn(6, 7, generator=generator), dim=-1)
    loss = thermal_contrastive_distillation_loss(normalized_student, teacher, layout)
    loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert all(torch.count_nonzero(band) > 0 for band in student.grad.chunk(2, dim=-1))


def test_each_band_matching_full_teacher_gives_zero_loss() -> None:
    teacher = F.normalize(
        torch.randn(6, 4, generator=torch.Generator().manual_seed(42)), dim=-1
    )
    student = torch.cat([teacher, teacher], dim=-1)
    loss = thermal_contrastive_distillation_loss(
        student, teacher, ThermalEmbeddingLayout((0.03, 0.2), 8)
    )
    torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-6, rtol=0)


def test_distillation_loss_preserves_per_band_unit_norms() -> None:
    from dataclasses import replace

    plain = create_test_model()
    sharded = plain.shard_lexical_features(
        plain.lexical_featurize(
            plain.tokenize(["luxical sparse", "dense model", "runtime"])
        )
    )
    teacher = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 1.0]])
    torch.testing.assert_close(
        distillation_loss(plain, sharded, teacher, loss_temperature=0.05),
        contrastive_distillation_loss(
            plain.project_sparse_to_dense(sharded), F.normalize(teacher, dim=-1), 0.05
        ),
    )

    layout = ThermalEmbeddingLayout((0.02, 0.05, 0.2), 3)
    thermal = replace(plain, thermal_layout=layout)
    expected_thermal = distillation_loss(thermal, sharded, teacher)
    torch.testing.assert_close(
        expected_thermal,
        thermal_contrastive_distillation_loss(
            thermal.project_sparse_to_dense(sharded), teacher, layout
        ),
    )
