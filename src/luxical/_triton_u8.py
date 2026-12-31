"""Lazy Triton CUDA kernel for asymmetric uint8 weighted EmbeddingBag."""

from __future__ import annotations

from typing import Any

import torch

_TRITON_KERNEL: Any | None = None


def _get_triton_kernel() -> Any:
    """Lazily compile and cache the Triton kernel on first CUDA call."""
    global _TRITON_KERNEL
    if _TRITON_KERNEL is not None:
        return _TRITON_KERNEL
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError(
            "Triton is required for quantized uint8 EmbeddingBag on CUDA."
        ) from exc

    @triton.jit
    def _embedding_bag_u8_kernel(
        qweight_ptr,
        scales_ptr,
        biases_ptr,
        indices_ptr,
        offsets_ptr,
        weights_ptr,
        out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        bag_id = tl.program_id(0)
        d_block = tl.program_id(1)
        d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        start = tl.load(offsets_ptr + bag_id)
        end = tl.load(offsets_ptr + bag_id + 1)

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        bias_acc = tl.zeros((), dtype=tl.float32)

        for pos in range(start, end):
            row_idx = tl.load(indices_ptr + pos)
            w = tl.load(weights_ptr + pos)
            s = tl.load(scales_ptr + row_idx)
            b = tl.load(biases_ptr + row_idx)
            q = tl.load(
                qweight_ptr + row_idx * D + d_offs,
                mask=d_mask,
                other=0,
            ).to(tl.float32)
            acc += (w * s) * q
            bias_acc += w * b

        acc = acc + bias_acc
        tl.store(out_ptr + bag_id * D + d_offs, acc, mask=d_mask)

    _TRITON_KERNEL = _embedding_bag_u8_kernel
    return _TRITON_KERNEL


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def embedding_bag_u8_cuda(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Asymmetric uint8 weighted EmbeddingBag on CUDA via Triton."""
    if not qweight.is_cuda:
        raise NotImplementedError(
            f"embedding_bag_u8_cuda requires CUDA tensors, got {qweight.device}."
        )
    num_bags = int(offsets.numel()) - 1
    dim = int(qweight.shape[1])
    if num_bags == 0 or dim == 0:
        return torch.zeros((num_bags, dim), dtype=torch.float32, device=qweight.device)

    kernel = _get_triton_kernel()
    qweight_c = qweight.contiguous()
    scales_c = scales.contiguous()
    biases_c = biases.contiguous()
    indices_c = indices.to(dtype=torch.int64).contiguous()
    offsets_c = offsets.to(dtype=torch.int64).contiguous()
    weights_c = weights.to(dtype=torch.float32).contiguous()

    out = torch.empty((num_bags, dim), dtype=torch.float32, device=qweight.device)
    block_d = min(1024, max(16, _next_power_of_two(dim)))
    grid = (num_bags, (dim + block_d - 1) // block_d)
    kernel[grid](
        qweight_c,
        scales_c,
        biases_c,
        indices_c,
        offsets_c,
        weights_c,
        out,
        D=dim,
        BLOCK_D=block_d,
    )
    return out
