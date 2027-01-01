"""Lazy Triton CUDA kernels for fused bidirectional sequence scan and scaled LayerNorm (with PyTorch fallbacks).

Architecture:
- `_sequence_fused_pool_{fwd,bwd}_kernel`: fuses both directions (grid `(B, 2)`), write-gate
  `r = sigmoid(r_logit)`, `a = tanh(a_raw)`, and online log-sum-exp document-query pooling into a
  single pass over `[B, L, 4*D]` so `h` never round-trips through HBM during inference (`SAVE_H=False`).
  Each CTA holds the full `state_dim` state vector in a single `BLOCK_D` tile (`<= 512`) so the
  document-query dot product stays intra-CTA without cross-CTA synchronization; `state_dim > 512`
  falls back to sequential PyTorch and is substantially slower on GPU.
- `_scaled_ln_{fwd,bwd}_kernel`: fuses `x * scale -> LayerNorm` for `TiedNgramEmbedder` with
  4 rows per CTA to amortize launch overhead across large `(B * L, D)` token matrices.
"""

from __future__ import annotations

from typing import Any

import torch

# Max state_dim supported by the single-CTA fused sequence Triton kernel; wider state_dims
# exceed comfortable per-CTA register budgets and fall back to sequential PyTorch.
MAX_FUSED_TRITON_STATE_DIM = 512
MAX_FUSED_TRITON_LN_DIM = 1024
_MASK_NEG_INF = -1e9

_TRITON_KERNELS: tuple[Any, ...] | None = None
_TRITON_AVAILABLE: bool | None = None


def _get_triton_kernels() -> tuple[Any, ...] | None:
    """Lazily compile and cache the Triton forward/backward kernels on first CUDA call."""
    global _TRITON_KERNELS, _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is False:
        return None
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    try:
        import triton
        import triton.language as tl
    except ImportError:
        _TRITON_AVAILABLE = False
        return None
    # Triton evaluates `from __future__ import annotations` string annotations
    # against module globals, so expose `tl` there on first lazy import.
    globals()["tl"] = tl

    @triton.jit
    def _sequence_fused_pool_fwd_kernel(
        ab_ptr,
        r_ptr,
        q_ptr,
        lengths_ptr,
        hf_ptr,
        hb_ptr,
        scores_ptr,
        lse_ptr,
        u_ptr,
        seq_len,
        d_model,
        ab_stride_b,
        ab_stride_t,
        r_stride_b,
        r_stride_t,
        h_stride_b,
        h_stride_t,
        q_stride_b,
        s_stride_dir,
        s_stride_b,
        u_stride_dir,
        u_stride_b,
        SAVE_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_b = tl.program_id(0).to(tl.int64)
        pid_dir = tl.program_id(1)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < d_model
        offs_d_i64 = offs_d.to(tl.int64)

        doc_len = tl.load(lengths_ptr + pid_b).to(tl.int32)
        doc_len = tl.minimum(tl.maximum(doc_len, 0), seq_len)

        ab_sb = tl.cast(ab_stride_b, tl.int64)
        ab_st = tl.cast(ab_stride_t, tl.int64)
        r_sb = tl.cast(r_stride_b, tl.int64)
        r_st = tl.cast(r_stride_t, tl.int64)
        h_sb = tl.cast(h_stride_b, tl.int64)
        h_st = tl.cast(h_stride_t, tl.int64)
        q_sb = tl.cast(q_stride_b, tl.int64)
        s_sd = tl.cast(s_stride_dir, tl.int64)
        s_sb = tl.cast(s_stride_b, tl.int64)
        u_sd = tl.cast(u_stride_dir, tl.int64)
        u_sb = tl.cast(u_stride_b, tl.int64)

        d_i64 = tl.cast(d_model, tl.int64)
        dir_i64 = tl.cast(pid_dir, tl.int64)
        off_a = dir_i64 * (2 * d_i64)
        off_b = off_a + d_i64
        out_h_ptr = hb_ptr if pid_dir == 1 else hf_ptr

        q_vec = tl.load(q_ptr + pid_b * q_sb + offs_d_i64, mask=d_mask, other=0.0).to(
            tl.float32
        )

        t0 = (doc_len - 1) if pid_dir == 1 else 0
        t0_i64 = tl.cast(t0, tl.int64)
        step_ab = -ab_st if pid_dir == 1 else ab_st
        step_r = -r_st if pid_dir == 1 else r_st
        step_h = -h_st if pid_dir == 1 else h_st
        step_s = -1 if pid_dir == 1 else 1

        ab_row = pid_b * ab_sb + t0_i64 * ab_st
        r_off = pid_b * r_sb + t0_i64 * r_st + dir_i64
        h_row = pid_b * h_sb + t0_i64 * h_st
        s_off = dir_i64 * s_sd + pid_b * s_sb + t0_i64

        h_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        u_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        m_acc = 0.0
        l_acc = 0.0

        for step in range(0, doc_len):
            a_raw = tl.load(
                ab_ptr + ab_row + off_a + offs_d_i64, mask=d_mask, other=0.0
            ).to(tl.float32)
            b_val = tl.load(
                ab_ptr + ab_row + off_b + offs_d_i64, mask=d_mask, other=0.0
            ).to(tl.float32)
            r_logit = tl.load(r_ptr + r_off).to(tl.float32)

            # Compute tanh via `2 * sigmoid(2x) - 1` (single fast hardware ex2 path in Triton)
            # and keep recurrence/pooling state in fp32 even under bf16 autocast to prevent drift.
            a = 2.0 * tl.sigmoid(2.0 * a_raw) - 1.0
            r = tl.sigmoid(r_logit)
            a_eff = (1.0 - r) + r * a
            h_acc = a_eff * h_acc + r * b_val

            if SAVE_H:
                tl.store(out_h_ptr + h_row + offs_d_i64, h_acc, mask=d_mask)

            score = tl.sum(tl.where(d_mask, h_acc * q_vec, 0.0), axis=0)
            if SAVE_H:
                tl.store(scores_ptr + s_off, score)

            # Online FlashAttention-style log-sum-exp pooling avoids materializing [B, L, D].
            if step == 0:
                m_acc = score
                l_acc = 1.0
                u_acc = h_acc
            else:
                m_new = tl.maximum(m_acc, score)
                scale_old = tl.exp(m_acc - m_new)
                w_cur = tl.exp(score - m_new)
                l_acc = l_acc * scale_old + w_cur
                u_acc = u_acc * scale_old + h_acc * w_cur
                m_acc = m_new

            ab_row += step_ab
            r_off += step_r
            h_row += step_h
            s_off += step_s

        u_out = tl.where(doc_len > 0, u_acc / tl.maximum(l_acc, 1e-12), 0.0)
        tl.store(u_ptr + dir_i64 * u_sd + pid_b * u_sb + offs_d_i64, u_out, mask=d_mask)
        if SAVE_H:
            lse_val = tl.where(
                doc_len > 0, m_acc + tl.log(tl.maximum(l_acc, 1e-12)), 0.0
            )
            tl.store(lse_ptr + dir_i64 * tl.num_programs(0) + pid_b, lse_val)

    @triton.jit
    def _sequence_fused_pool_bwd_kernel(
        ab_ptr,
        r_ptr,
        q_ptr,
        lengths_ptr,
        hf_ptr,
        hb_ptr,
        scores_ptr,
        lse_ptr,
        u_ptr,
        grad_u_ptr,
        grad_ab_ptr,
        grad_r_ptr,
        grad_q_dir_ptr,
        seq_len,
        d_model,
        ab_stride_b,
        ab_stride_t,
        r_stride_b,
        r_stride_t,
        h_stride_b,
        h_stride_t,
        q_stride_b,
        s_stride_dir,
        s_stride_b,
        u_stride_dir,
        u_stride_b,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid_b = tl.program_id(0).to(tl.int64)
        pid_dir = tl.program_id(1)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < d_model
        offs_d_i64 = offs_d.to(tl.int64)

        doc_len = tl.load(lengths_ptr + pid_b).to(tl.int32)
        doc_len = tl.minimum(tl.maximum(doc_len, 0), seq_len)

        ab_sb = tl.cast(ab_stride_b, tl.int64)
        ab_st = tl.cast(ab_stride_t, tl.int64)
        r_sb = tl.cast(r_stride_b, tl.int64)
        r_st = tl.cast(r_stride_t, tl.int64)
        h_sb = tl.cast(h_stride_b, tl.int64)
        h_st = tl.cast(h_stride_t, tl.int64)
        q_sb = tl.cast(q_stride_b, tl.int64)
        s_sd = tl.cast(s_stride_dir, tl.int64)
        s_sb = tl.cast(s_stride_b, tl.int64)
        u_sd = tl.cast(u_stride_dir, tl.int64)
        u_sb = tl.cast(u_stride_b, tl.int64)

        d_i64 = tl.cast(d_model, tl.int64)
        dir_i64 = tl.cast(pid_dir, tl.int64)
        off_a = dir_i64 * (2 * d_i64)
        off_b = off_a + d_i64
        h_dir_ptr = hb_ptr if pid_dir == 1 else hf_ptr

        q_vec = tl.load(q_ptr + pid_b * q_sb + offs_d_i64, mask=d_mask, other=0.0).to(
            tl.float32
        )
        u_off = dir_i64 * u_sd + pid_b * u_sb + offs_d_i64
        u_vec = tl.load(u_ptr + u_off, mask=d_mask, other=0.0).to(tl.float32)
        gu_vec = tl.load(grad_u_ptr + u_off, mask=d_mask, other=0.0).to(tl.float32)
        u_dot_gu = tl.sum(tl.where(d_mask, u_vec * gu_vec, 0.0), axis=0)
        lse_val = tl.load(lse_ptr + dir_i64 * tl.num_programs(0) + pid_b).to(tl.float32)

        t0 = 0 if pid_dir == 1 else (doc_len - 1)
        t0_i64 = tl.cast(t0, tl.int64)
        step_ab = ab_st if pid_dir == 1 else -ab_st
        step_r = r_st if pid_dir == 1 else -r_st
        step_h = h_st if pid_dir == 1 else -h_st
        step_s = 1 if pid_dir == 1 else -1

        ab_row = pid_b * ab_sb + t0_i64 * ab_st
        r_off = pid_b * r_sb + t0_i64 * r_st + dir_i64
        h_row = pid_b * h_sb + t0_i64 * h_st
        s_off = dir_i64 * s_sd + pid_b * s_sb + t0_i64

        h_cur = tl.load(
            h_dir_ptr + h_row + offs_d_i64, mask=d_mask & (doc_len > 0), other=0.0
        ).to(tl.float32)
        g_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        grad_q_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for step in range(0, doc_len):
            score = tl.load(scores_ptr + s_off).to(tl.float32)
            w_t = tl.exp(score - lse_val)
            h_dot_gu = tl.sum(tl.where(d_mask, h_cur * gu_vec, 0.0), axis=0)
            d_score = w_t * (h_dot_gu - u_dot_gu)
            gh = w_t * gu_vec + d_score * q_vec
            grad_q_acc += d_score * h_cur
            g_t = g_acc + gh

            a_raw = tl.load(
                ab_ptr + ab_row + off_a + offs_d_i64, mask=d_mask, other=0.0
            ).to(tl.float32)
            b_val = tl.load(
                ab_ptr + ab_row + off_b + offs_d_i64, mask=d_mask, other=0.0
            ).to(tl.float32)
            r_logit = tl.load(r_ptr + r_off).to(tl.float32)

            a = 2.0 * tl.sigmoid(2.0 * a_raw) - 1.0
            r = tl.sigmoid(r_logit)

            has_prev = step < (doc_len - 1)
            h_prev = tl.load(
                h_dir_ptr + h_row + step_h + offs_d_i64,
                mask=d_mask & has_prev,
                other=0.0,
            ).to(tl.float32)

            grad_b = g_t * r
            grad_a_raw = grad_b * h_prev * (1.0 - a * a)
            tl.store(grad_ab_ptr + ab_row + off_a + offs_d_i64, grad_a_raw, mask=d_mask)
            tl.store(grad_ab_ptr + ab_row + off_b + offs_d_i64, grad_b, mask=d_mask)

            grad_r_elem = g_t * ((a - 1.0) * h_prev + b_val) * r * (1.0 - r)
            grad_r_sum = tl.sum(tl.where(d_mask, grad_r_elem, 0.0), axis=0)
            tl.store(grad_r_ptr + r_off, grad_r_sum)

            a_eff = (1.0 - r) + r * a
            g_acc = a_eff * g_t
            h_cur = h_prev

            ab_row += step_ab
            r_off += step_r
            h_row += step_h
            s_off += step_s

        tl.store(grad_q_dir_ptr + u_off, grad_q_acc, mask=d_mask)

        zeros = tl.zeros([BLOCK_D], dtype=tl.float32)
        z_ab = pid_b * ab_sb + tl.cast(doc_len, tl.int64) * ab_st
        z_r = pid_b * r_sb + tl.cast(doc_len, tl.int64) * r_st + dir_i64
        for _t in range(doc_len, seq_len):
            tl.store(grad_ab_ptr + z_ab + off_a + offs_d_i64, zeros, mask=d_mask)
            tl.store(grad_ab_ptr + z_ab + off_b + offs_d_i64, zeros, mask=d_mask)
            tl.store(grad_r_ptr + z_r, 0.0)
            z_ab += ab_st
            z_r += r_st

    @triton.jit
    def _scaled_ln_fwd_kernel(
        x_ptr,
        s_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        mu_ptr,
        rstd_ptr,
        n_rows,
        d_model,
        eps,
        SAVE_STATS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_model
        d_i64 = tl.cast(d_model, tl.int64)
        d_offs_i64 = tl.cast(d_offs, tl.int64)
        wv = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        inv_d = 1.0 / tl.cast(d_model, tl.float32)
        base_r = pid * ROWS_PER_CTA
        for i in range(0, ROWS_PER_CTA):
            r = base_r + i
            if r < n_rows:
                r_i64 = tl.cast(r, tl.int64)
                row_off = r_i64 * d_i64 + d_offs_i64
                xv = tl.load(x_ptr + row_off, mask=d_mask, other=0.0).to(tl.float32)
                sv = tl.load(s_ptr + r_i64).to(tl.float32)
                zv = xv * sv
                mu = tl.sum(zv, axis=0) * inv_d
                zc = tl.where(d_mask, zv - mu, 0.0)
                var = tl.sum(zc * zc, axis=0) * inv_d
                rstd = tl.rsqrt(var + eps)
                xhat = zc * rstd
                yv = xhat * wv + bv
                tl.store(y_ptr + row_off, yv.to(y_ptr.dtype.element_ty), mask=d_mask)
                if SAVE_STATS:
                    tl.store(mu_ptr + r_i64, mu)
                    tl.store(rstd_ptr + r_i64, rstd)

    @triton.jit
    def _scaled_ln_bwd_kernel(
        x_ptr,
        s_ptr,
        w_ptr,
        mu_ptr,
        rstd_ptr,
        dy_ptr,
        dx_ptr,
        ds_ptr,
        dw_ptr,
        db_ptr,
        n_rows,
        d_model,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_model
        d_i64 = tl.cast(d_model, tl.int64)
        d_offs_i64 = tl.cast(d_offs, tl.int64)
        wv = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        inv_d = 1.0 / tl.cast(d_model, tl.float32)
        base_r = pid * ROWS_PER_CTA
        for i in range(0, ROWS_PER_CTA):
            r = base_r + i
            if r < n_rows:
                r_i64 = tl.cast(r, tl.int64)
                row_off = r_i64 * d_i64 + d_offs_i64
                xv = tl.load(x_ptr + row_off, mask=d_mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + row_off, mask=d_mask, other=0.0).to(tl.float32)
                sv = tl.load(s_ptr + r_i64).to(tl.float32)
                mu = tl.load(mu_ptr + r_i64)
                rstd = tl.load(rstd_ptr + r_i64)
                xhat = tl.where(d_mask, (xv * sv - mu) * rstd, 0.0)
                dw_acc += dy * xhat
                db_acc += dy
                dy_w = tl.where(d_mask, dy * wv, 0.0)
                c1 = tl.sum(dy_w, axis=0) * inv_d
                c2 = tl.sum(dy_w * xhat, axis=0) * inv_d
                dz = rstd * (dy_w - c1 - xhat * c2)
                dx = sv * dz
                ds = tl.sum(tl.where(d_mask, dz * xv, 0.0), axis=0)
                tl.store(dx_ptr + row_off, dx.to(dx_ptr.dtype.element_ty), mask=d_mask)
                tl.store(ds_ptr + r_i64, ds.to(ds_ptr.dtype.element_ty))
        tl.atomic_add(dw_ptr + d_offs, dw_acc, mask=d_mask)
        tl.atomic_add(db_ptr + d_offs, db_acc, mask=d_mask)

    _TRITON_KERNELS = (
        _sequence_fused_pool_fwd_kernel,
        _sequence_fused_pool_bwd_kernel,
        _scaled_ln_fwd_kernel,
        _scaled_ln_bwd_kernel,
    )
    _TRITON_AVAILABLE = True
    return _TRITON_KERNELS


def pytorch_signed_linear_scan(
    a: torch.Tensor, b: torch.Tensor, *, reverse: bool = False
) -> torch.Tensor:
    """Exact sequential FP32 recurrence h_t = a_t * h_{t-1} + b_t for CPU/MPS/parity tests."""
    bsz, seq_len, d_model = a.shape
    a_f = a.float()
    b_f = b.float()
    if seq_len == 0:
        return torch.empty((bsz, 0, d_model), device=a.device, dtype=torch.float32)
    h = torch.zeros((bsz, d_model), device=a.device, dtype=torch.float32)
    steps: list[torch.Tensor] = [h] * seq_len
    order = range(seq_len - 1, -1, -1) if reverse else range(seq_len)
    for t in order:
        h = a_f[:, t, :] * h + b_f[:, t, :]
        steps[t] = h
    return torch.stack(steps, dim=1)


class _TritonSequenceScanAndPoolFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        proj_ab: torch.Tensor,
        r_logits: torch.Tensor | None,
        q_doc: torch.Tensor,
        lengths: torch.Tensor,
        d_model: int,
        save_h: bool,
    ) -> torch.Tensor:
        kernels = _get_triton_kernels()
        assert kernels is not None
        fwd_kernel = kernels[0]
        packed = r_logits is None
        ab_c = proj_ab.contiguous()
        bsz, seq_len, ab_width = ab_c.shape
        if packed:
            assert ab_width >= 4 * d_model + 2
            r_c = ab_c[:, :, 4 * d_model : 4 * d_model + 2]
        else:
            assert r_logits is not None
            assert ab_width == 4 * d_model
            r_c = r_logits.contiguous()
            assert r_c.shape == (bsz, seq_len, 2)
        q_c = q_doc.contiguous()
        len_c = lengths.contiguous()
        assert q_c.shape == (bsz, d_model)
        u_both = torch.empty((2, bsz, d_model), device=ab_c.device, dtype=torch.float32)
        if save_h:
            h_f = torch.empty(
                (bsz, seq_len, d_model), device=ab_c.device, dtype=ab_c.dtype
            )
            h_b = torch.empty(
                (bsz, seq_len, d_model), device=ab_c.device, dtype=ab_c.dtype
            )
            scores = torch.empty(
                (2, bsz, seq_len), device=ab_c.device, dtype=torch.float32
            )
            lse = torch.empty((2, bsz), device=ab_c.device, dtype=torch.float32)
        else:
            h_f = torch.empty((1,), device=ab_c.device, dtype=ab_c.dtype)
            h_b = h_f
            scores = torch.empty((1,), device=ab_c.device, dtype=torch.float32)
            lse = scores

        if bsz > 0 and seq_len > 0 and d_model > 0:
            block_d, fwd_warps = _select_block_d(d_model)
            assert d_model <= block_d
            grid = (bsz, 2)
            fwd_kernel[grid](
                ab_c,
                r_c,
                q_c,
                len_c,
                h_f,
                h_b,
                scores,
                lse,
                u_both,
                seq_len=seq_len,
                d_model=d_model,
                ab_stride_b=ab_c.stride(0),
                ab_stride_t=ab_c.stride(1),
                r_stride_b=r_c.stride(0),
                r_stride_t=r_c.stride(1),
                h_stride_b=seq_len * d_model,
                h_stride_t=d_model,
                q_stride_b=d_model,
                s_stride_dir=bsz * seq_len,
                s_stride_b=seq_len,
                u_stride_dir=bsz * d_model,
                u_stride_b=d_model,
                SAVE_H=save_h,
                BLOCK_D=block_d,
                num_warps=fwd_warps,
            )
        else:
            u_both.zero_()
        ctx.save_for_backward(ab_c, r_c, q_c, len_c, h_f, h_b, scores, lse, u_both)
        ctx.d_model = d_model
        ctx.packed = packed
        return u_both

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_u_both: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, None, None, None]:
        kernels = _get_triton_kernels()
        assert kernels is not None
        bwd_kernel = kernels[1]
        ab_c, r_c, q_c, len_c, h_f, h_b, scores, lse, u_both = ctx.saved_tensors
        d_model: int = ctx.d_model
        packed: bool = ctx.packed
        gu_c = grad_u_both.contiguous()
        bsz, seq_len, ab_width = ab_c.shape
        grad_ab = torch.empty_like(ab_c)
        if packed:
            if ab_width > 4 * d_model + 2:
                grad_ab[:, :, 4 * d_model + 2 :].zero_()
            grad_r = grad_ab[:, :, 4 * d_model : 4 * d_model + 2]
        else:
            grad_r = torch.empty_like(r_c)
        grad_q_dir = torch.empty(
            (2, bsz, d_model), device=q_c.device, dtype=torch.float32
        )
        if bsz > 0 and seq_len > 0 and d_model > 0:
            block_d, bwd_warps = _select_block_d(d_model)
            grid = (bsz, 2)
            bwd_kernel[grid](
                ab_c,
                r_c,
                q_c,
                len_c,
                h_f,
                h_b,
                scores,
                lse,
                u_both,
                gu_c,
                grad_ab,
                grad_r,
                grad_q_dir,
                seq_len=seq_len,
                d_model=d_model,
                ab_stride_b=ab_c.stride(0),
                ab_stride_t=ab_c.stride(1),
                r_stride_b=r_c.stride(0),
                r_stride_t=r_c.stride(1),
                h_stride_b=seq_len * d_model,
                h_stride_t=d_model,
                q_stride_b=d_model,
                s_stride_dir=bsz * seq_len,
                s_stride_b=seq_len,
                u_stride_dir=bsz * d_model,
                u_stride_b=d_model,
                BLOCK_D=block_d,
                num_warps=bwd_warps,
            )
            grad_q = grad_q_dir[0] + grad_q_dir[1]
        else:
            grad_ab.zero_()
            if not packed:
                grad_r.zero_()
            grad_q = torch.zeros_like(q_c)
        return (
            grad_ab,
            None if packed else grad_r,
            grad_q.to(q_c.dtype),
            None,
            None,
            None,
        )


def triton_sequence_scan_and_pool(
    proj_ab: torch.Tensor,
    r_logits: torch.Tensor | None,
    q_doc: torch.Tensor,
    lengths: torch.Tensor,
    d_model: int,
) -> torch.Tensor:
    """Fused bidirectional sequence scan + document-query pooling -> `[B, 2*D]`.

    If `r_logits` is `None`, `proj_ab` is treated as a packed `[B, L, >= 4*D + 2]`
    tensor containing `[a_fwd, b_fwd, a_bwd, b_bwd, r_fwd, r_bwd, (optional pad)]`.

    The fused CUDA Triton kernel keeps the full `d_model` state in a single CTA
    (`d_model <= MAX_FUSED_TRITON_STATE_DIM = 512`); wider `d_model` falls back to
    sequential PyTorch (`pytorch_signed_linear_scan`) and is substantially slower on GPU.
    """
    if (
        proj_ab.is_cuda
        and d_model <= MAX_FUSED_TRITON_STATE_DIM
        and _get_triton_kernels() is not None
    ):
        save_h = torch.is_grad_enabled() and (
            proj_ab.requires_grad
            or (r_logits is not None and r_logits.requires_grad)
            or q_doc.requires_grad
        )
        u_both = _TritonSequenceScanAndPoolFn.apply(
            proj_ab, r_logits, q_doc, lengths, d_model, save_h
        )
        assert isinstance(u_both, torch.Tensor)
        return torch.cat([u_both[0], u_both[1]], dim=-1)

    if r_logits is None:
        ab_eff = proj_ab[..., : 4 * d_model]
        r_eff = proj_ab[..., 4 * d_model : 4 * d_model + 2]
    else:
        ab_eff = proj_ab
        r_eff = r_logits
    seq_len = proj_ab.shape[1]
    positions = torch.arange(seq_len, device=proj_ab.device).unsqueeze(0)
    mask = positions < lengths.unsqueeze(1)
    m_f = mask.unsqueeze(-1)
    a_fwd = torch.tanh(ab_eff[..., :d_model]).float()
    b_fwd = ab_eff[..., d_model : 2 * d_model].float()
    a_bwd = torch.tanh(ab_eff[..., 2 * d_model : 3 * d_model]).float()
    b_bwd = ab_eff[..., 3 * d_model : 4 * d_model].float()
    r_f = torch.sigmoid(r_eff[..., 0:1].float())
    r_b = torch.sigmoid(r_eff[..., 1:2].float())
    zeros_d = torch.zeros_like(a_fwd)
    h_f = pytorch_signed_linear_scan(
        torch.where(m_f, (1.0 - r_f) + r_f * a_fwd, zeros_d),
        torch.where(m_f, r_f * b_fwd, zeros_d),
        reverse=False,
    )
    h_b = pytorch_signed_linear_scan(
        torch.where(m_f, (1.0 - r_b) + r_b * a_bwd, zeros_d),
        torch.where(m_f, r_b * b_bwd, zeros_d),
        reverse=True,
    )
    q_col = q_doc.float().unsqueeze(-1)
    scores_f = torch.bmm(h_f, q_col).squeeze(-1).masked_fill(~mask, _MASK_NEG_INF)
    scores_b = torch.bmm(h_b, q_col).squeeze(-1).masked_fill(~mask, _MASK_NEG_INF)
    w_f = torch.softmax(scores_f, dim=-1).unsqueeze(1)
    w_b = torch.softmax(scores_b, dim=-1).unsqueeze(1)
    non_empty = (lengths > 0).unsqueeze(-1).float()
    u_f = torch.bmm(w_f, h_f).squeeze(1) * non_empty
    u_b = torch.bmm(w_b, h_b).squeeze(1) * non_empty
    return torch.cat([u_f, u_b], dim=-1)


class _TritonScaledLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        save_stats: bool,
    ) -> torch.Tensor:
        kernels = _get_triton_kernels()
        assert kernels is not None
        fwd_kernel = kernels[2]
        x_c = x.contiguous()
        s_c = scale.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        n_rows, d_model = x_c.shape
        y = torch.empty_like(x_c)
        if save_stats:
            mu = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
            rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        else:
            mu = torch.empty((1,), device=x_c.device, dtype=torch.float32)
            rstd = mu
        if n_rows > 0 and d_model > 0:
            block_d = 1 << (d_model - 1).bit_length()
            block_d = max(64, block_d)
            num_warps = 2 if block_d <= 256 else 4
            rows_per_cta = 4
            fwd_kernel[(_cdiv(n_rows, rows_per_cta),)](
                x_c,
                s_c,
                w_c,
                b_c,
                y,
                mu,
                rstd,
                n_rows=n_rows,
                d_model=d_model,
                eps=eps,
                SAVE_STATS=save_stats,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_c, s_c, w_c, mu, rstd)
        ctx.bias_dtype = b_c.dtype
        return y

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        kernels = _get_triton_kernels()
        assert kernels is not None
        bwd_kernel = kernels[3]
        x_c, s_c, w_c, mu, rstd = ctx.saved_tensors
        dy_c = grad_y.contiguous()
        n_rows, d_model = x_c.shape
        dx = torch.empty_like(x_c)
        ds = torch.empty_like(s_c)
        dw = torch.zeros((d_model,), device=x_c.device, dtype=torch.float32)
        db = torch.zeros((d_model,), device=x_c.device, dtype=torch.float32)
        if n_rows > 0 and d_model > 0:
            block_d = max(64, 1 << (d_model - 1).bit_length())
            num_warps = 2 if block_d <= 256 else 4
            rows_per_cta = 32
            grid = (_cdiv(n_rows, rows_per_cta),)
            bwd_kernel[grid](
                x_c,
                s_c,
                w_c,
                mu,
                rstd,
                dy_c,
                dx,
                ds,
                dw,
                db,
                n_rows=n_rows,
                d_model=d_model,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
        return dx, ds, dw.to(w_c.dtype), db.to(ctx.bias_dtype), None, None


def triton_scaled_layernorm(
    x: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused `LayerNorm(x * scale[:, None], weight, bias, eps).to(x.dtype)`."""
    if (
        x.is_cuda
        and x.shape[-1] <= MAX_FUSED_TRITON_LN_DIM
        and _get_triton_kernels() is not None
    ):
        save_stats = torch.is_grad_enabled() and (
            x.requires_grad
            or scale.requires_grad
            or weight.requires_grad
            or bias.requires_grad
        )
        out = _TritonScaledLayerNormFn.apply(x, scale, weight, bias, eps, save_stats)
        assert isinstance(out, torch.Tensor)
        return out
    return torch.nn.functional.layer_norm(
        (x * scale.unsqueeze(-1)).to(dtype=weight.dtype),
        (x.shape[-1],),
        weight,
        bias,
        eps,
    ).to(dtype=x.dtype)


def _cdiv(n: int, d: int) -> int:
    return (n + d - 1) // d


def _select_block_d(d_model: int) -> tuple[int, int]:
    if d_model <= 64:
        return 64, 2
    if d_model <= 128:
        return 128, 2
    if d_model <= 256:
        return 256, 2
    return MAX_FUSED_TRITON_STATE_DIM, 4
