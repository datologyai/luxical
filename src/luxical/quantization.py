"""Quantization utilities for Luxical weights and embeddings."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray

from luxical._native import uniform_scalar_quantize_u8


def fast_8bit_uniform_scalar_quantize(
    emb_matrix: NDArray[np.float32], limit: float
) -> NDArray[np.uint8]:
    """Uniformly quantize float32 embeddings in ``[-limit, limit]`` to ``uint8``."""
    assert limit > 0
    return uniform_scalar_quantize_u8(
        np.ascontiguousarray(emb_matrix, dtype=np.float32), float(limit)
    )


def dequantize_8bit_uniform_scalar_quantized(
    emb_quantized: NDArray[np.uint8], limit: float
) -> NDArray[np.float32]:
    """Dequantize ``uint8`` embeddings produced by :func:`fast_8bit_uniform_scalar_quantize`."""
    assert limit > 0
    bin_width = 2.0 * limit / 255.0
    return -np.float32(limit) + np.float32(bin_width) * emb_quantized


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
