import logging
import math
from collections.abc import Iterable, Mapping

import torch
import torch.nn.functional as F

from luxical.model import LuxicalEmbeddingModel
from luxical.sparse_to_dense import ShardedCsrBatch
from luxical.thermal import ThermalEmbeddingLayout


logger = logging.getLogger(__name__)


def wsd_lr_schedule(
    step: int, total_steps: int, num_warmup: int, num_decay: int
) -> float:
    if step < num_warmup:
        return step / num_warmup
    if step > total_steps - num_decay:
        return (total_steps - step) / num_decay
    return 1.0


def cosine_lr_schedule(step: int, total_steps: int, num_warmup: int) -> float:
    if step < num_warmup:
        return step / num_warmup
    progress = (step - num_warmup) / (total_steps - num_warmup)
    return (1 + math.cos(math.pi * progress)) / 2


def equal_beta_adamw(
    params: Iterable[torch.nn.Parameter],
    lr: float,
    beta: float = 0.9,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> torch.optim.AdamW:
    """Creates an AdamW optimizer with a single beta value for all parameters.

    Uses different default arguments than the standard AdamW optimizer better suited
    to our training usecase.
    """
    optimizer = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(beta, beta),
        eps=eps,
        weight_decay=weight_decay,
    )
    return optimizer


def remove_diagonal(x: torch.Tensor) -> torch.Tensor:
    """Removes the diagonal from a b x b shaped Gram matrix, leaving a b x (b - 1)
    shaped matrix with the trivial "always 1.0" self-similarity relationship removed.
    """
    assert x.ndim == 2 and x.size(0) == x.size(1), "x must be a square 2D tensor"
    mask = ~torch.eye(x.size(0), dtype=torch.bool, device=x.device)
    return x[mask].view(x.size(0), -1)


def ensemble_teacher_embeddings(
    teachers: Mapping[str, torch.Tensor], weights: Mapping[str, float]
) -> torch.Tensor:
    """Concatenate sqrt(weight) times unit vectors.

    This combination ensures that dot product of the result equals weighted cosine
    similarity of the components. Pass the result to contrastive_distillation_loss
    when the student width differs from the ensemble width.
    """
    # Normalize and validate weights.
    assert set(weights) == set(teachers)
    total = sum(weights.values())
    assert total > 0
    assert all(v >= 0 for v in weights.values())
    weights = {name: weight / total for name, weight in weights.items()}

    # Weighted concatenation of unit-normalized teacher vectors.
    weighted_teachers = [
        F.normalize(teachers[name], dim=-1) * math.sqrt(weight)
        for name, weight in weights.items()
    ]
    return torch.cat(weighted_teachers, dim=-1)


def contrastive_distillation_loss(
    student_embedding_batch: torch.Tensor,
    teacher_embedding_batch: torch.Tensor,
    loss_temperature: float,
) -> torch.Tensor:
    """KL divergence between off-diagonal Gram-matrix similarity distributions.

    Expects ``student_embedding_batch`` and ``teacher_embedding_batch`` to be
    L2-normalized so that ``X @ X.T`` gives cosine similarities. Prefer
    :func:`distillation_loss` when training a :class:`LuxicalEmbeddingModel`.
    """
    # Compute the gram matrices.
    gram_teacher = teacher_embedding_batch @ teacher_embedding_batch.T
    gram_student = student_embedding_batch @ student_embedding_batch.T

    # Remove the self-similarity diagonal from the gram matrices.
    gram_teacher = remove_diagonal(gram_teacher)
    gram_student = remove_diagonal(gram_student)

    # Loss is KL divergence when using scaled gram matrices as logits.
    loss = loss_temperature**2 * F.kl_div(
        input=F.log_softmax(gram_student / loss_temperature, dim=1),
        target=F.log_softmax(gram_teacher / loss_temperature, dim=1),
        log_target=True,
        reduction="batchmean",
    )
    return loss


def pointwise_teacher_loss(
    student: torch.Tensor, teacher_targets: torch.Tensor
) -> torch.Tensor:
    """Match teacher directions of the same width."""
    return (1 - F.cosine_similarity(student, teacher_targets, dim=-1)).mean()


def thermal_contrastive_distillation_loss(
    student_embedding_batch: torch.Tensor,
    teacher_embedding_batch: torch.Tensor,
    layout: ThermalEmbeddingLayout,
) -> torch.Tensor:
    """Train each student band to match the teacher's pairwise similarities.

    Each student band and each teacher row are L2-normalized to unit norm before
    forming Gram matrices, so ``student_embedding_batch`` may be either raw
    projector outputs or ``model.project_sparse_to_dense(...)`` outputs (whose
    bands are scaled by ``1 / sqrt(num_bands)``). Student and teacher batches
    contain the same examples in the same order; their embedding widths can
    differ. Every band uses the full teacher vectors and its temperature from
    ``layout``. Return the mean of the per-band KL losses, each multiplied by
    its squared temperature as in :func:`contrastive_distillation_loss`.
    """
    layout.validate_embeddings(student_embedding_batch)
    batch_size = student_embedding_batch.shape[0]
    student_bands = F.normalize(
        student_embedding_batch.unflatten(-1, (layout.num_bands, layout.band_dim)),
        dim=-1,
    ).transpose(0, 1)
    teacher = F.normalize(teacher_embedding_batch, dim=-1)
    gram_student = student_bands @ student_bands.transpose(-1, -2)
    off_diagonal = ~torch.eye(
        batch_size, dtype=torch.bool, device=student_embedding_batch.device
    )
    gram_student = gram_student[:, off_diagonal].view(
        layout.num_bands, batch_size, batch_size - 1
    )
    gram_teacher = remove_diagonal(teacher @ teacher.T)
    temperatures = student_embedding_batch.new_tensor(layout.temperatures).view(
        -1, 1, 1
    )
    losses = (
        F.kl_div(
            input=F.log_softmax(gram_student / temperatures, dim=-1),
            target=F.log_softmax(gram_teacher / temperatures, dim=-1),
            log_target=True,
            reduction="none",
        ).sum(dim=(-2, -1))
        / batch_size
    )
    return (losses * temperatures.flatten().square()).mean()


def distillation_loss(
    model: LuxicalEmbeddingModel,
    sharded_features: ShardedCsrBatch,
    teacher_embeddings: torch.Tensor,
    *,
    loss_temperature: float = 0.05,
) -> torch.Tensor:
    """Compute scalar or thermal contrastive KL distillation loss for ``model``."""
    if (
        teacher_embeddings.ndim != 2
        or teacher_embeddings.shape[0] != sharded_features.batch_size
    ):
        raise ValueError(
            "teacher_embeddings must be a 2D tensor matching sharded_features.batch_size."
        )
    if teacher_embeddings.shape[0] < 2:
        raise ValueError("distillation_loss requires a batch size of at least 2.")
    if model.thermal_layout is not None:
        return thermal_contrastive_distillation_loss(
            model.dense_projector(sharded_features),
            teacher_embeddings,
            model.thermal_layout,
        )
    if not math.isfinite(loss_temperature) or loss_temperature <= 0:
        raise ValueError(
            f"loss_temperature must be finite and positive, got {loss_temperature}."
        )
    return contrastive_distillation_loss(
        model.project_sparse_to_dense(sharded_features),
        F.normalize(teacher_embeddings, dim=-1),
        loss_temperature,
    )
