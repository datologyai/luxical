"""Per-row asymmetric ``uint8`` weight quantization utilities."""

from __future__ import annotations

import torch


def quantize_rows_asymmetric_u8(
    weight_v_by_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a ``(V, D)`` float weight matrix to per-row asymmetric ``uint8``.

    Each row ``i`` satisfies ``W[i] ≈ qweight[i].float() * scales[i] + biases[i]``.
    """
    if weight_v_by_d.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor, got shape {tuple(weight_v_by_d.shape)}."
        )
    w = weight_v_by_d.detach().to(dtype=torch.float32)
    row_min = w.amin(dim=1)
    row_max = w.amax(dim=1)
    span = row_max - row_min
    scales = (span / 255.0).contiguous()
    biases = row_min.contiguous()
    inv_scale = torch.where(
        span > 0.0,
        255.0 / span.clamp(min=1e-30),
        torch.zeros_like(span),
    )
    qweight = (
        torch.round((w - biases.unsqueeze(1)) * inv_scale.unsqueeze(1))
        .clamp_(0.0, 255.0)
        .to(dtype=torch.uint8)
        .contiguous()
    )
    return qweight, scales, biases


def dequantize_rows_asymmetric_u8(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
) -> torch.Tensor:
    """Dequantize per-row asymmetric ``uint8`` weights back to ``float32``."""
    return qweight.to(dtype=torch.float32) * scales.unsqueeze(1) + biases.unsqueeze(1)
