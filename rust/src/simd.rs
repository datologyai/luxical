//! Shared low-level SIMD and prefetch primitives for Luxical's Rust CPU kernels.
//!
//! # Kernel Engineering Principles
//! - **Single source of truth**: `embedding_bag_u8_cpu` and `mingru_wg1_cpu` share
//!   the same `u8 -> f32` dequantize-FMA, scalar-bias, and cache-line prefetch helpers
//!   rather than duplicating platform intrinsics.
//! - **Targeted x86-64 AVX2+FMA and aarch64 NEON with portable `pulp` fallback**:
//!   x86-64 builds with `-C target-cpu=x86-64-v3` (AVX2 + FMA) use 2× unrolled 8-wide
//!   `_mm256_cvtepu8_epi32` loads, and aarch64 builds use 16-byte NEON `vld1q_u8`
//!   register-widening (`u8 -> u16 -> u32 -> f32`) FMA loops — both eliminating the
//!   scalar stack-bounce buffer. Other targets run the safe `pulp::Simd` fallback with
//!   identical numerics.
//! - **Zero-allocation hot loops & single-item Rayon bypass**: inner loops operate on
//!   pre-allocated per-worker scratch buffers and bypass Rayon for single-document /
//!   single-thread calls to avoid thread-pool wakeup latency.
//! - **Strict boundary validation**: all PyO3 entry points validate slice contiguity,
//!   dimensions, and monotonic offsets before releasing the GIL.

use pulp::Simd;

/// Software prefetch hint for a single cache line to hide DRAM latency on random gathers.
#[inline(always)]
pub fn prefetch_row(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = ptr;
}

/// Prefetch a contiguous row of `span_bytes` using a 128-byte stride (pairing with
/// the hardware L2 adjacent-line prefetcher on x86-64 and aarch64).
#[inline(always)]
pub fn prefetch_span(base: *const u8, span_bytes: usize) {
    let mut off = 0usize;
    while off < span_bytes {
        prefetch_row(base.wrapping_add(off));
        off += 128;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline(always)]
fn accum_u8_scaled_avx2(dst: &mut [f32], src: &[u8], scale: f32) {
    use core::arch::x86_64::*;
    let n = dst.len();
    let mut i = 0usize;
    unsafe {
        let s_vec = _mm256_set1_ps(scale);
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        while i + 16 <= n {
            let bytes0 = _mm_loadl_epi64(src_ptr.add(i) as *const __m128i);
            let bytes1 = _mm_loadl_epi64(src_ptr.add(i + 8) as *const __m128i);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes0));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes1));
            let d0 = _mm256_loadu_ps(dst_ptr.add(i));
            let d1 = _mm256_loadu_ps(dst_ptr.add(i + 8));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_fmadd_ps(q0, s_vec, d0));
            _mm256_storeu_ps(dst_ptr.add(i + 8), _mm256_fmadd_ps(q1, s_vec, d1));
            i += 16;
        }
        while i + 8 <= n {
            let bytes = _mm_loadl_epi64(src_ptr.add(i) as *const __m128i);
            let q = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
            let d = _mm256_loadu_ps(dst_ptr.add(i));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_fmadd_ps(q, s_vec, d));
            i += 8;
        }
    }
    while i < n {
        dst[i] = (src[i] as f32).mul_add(scale, dst[i]);
        i += 1;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn accum_u8_scaled_neon(dst: &mut [f32], src: &[u8], scale: f32) {
    use core::arch::aarch64::*;
    let n = dst.len();
    let mut i = 0usize;
    unsafe {
        let s_vec = vdupq_n_f32(scale);
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        // Load 16 u8s in one vector instruction and widen in registers (u8 -> u16 -> u32 -> f32)
        // across 4 independent FMA pipelines to saturate aarch64 NEON execution units.
        while i + 16 <= n {
            let b16 = vld1q_u8(src_ptr.add(i));
            let u16_lo = vmovl_u8(vget_low_u8(b16));
            let u16_hi = vmovl_u8(vget_high_u8(b16));

            let q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo)));
            let q1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo)));
            let q2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi)));
            let q3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi)));

            let d0 = vld1q_f32(dst_ptr.add(i));
            let d1 = vld1q_f32(dst_ptr.add(i + 4));
            let d2 = vld1q_f32(dst_ptr.add(i + 8));
            let d3 = vld1q_f32(dst_ptr.add(i + 12));

            vst1q_f32(dst_ptr.add(i), vfmaq_f32(d0, q0, s_vec));
            vst1q_f32(dst_ptr.add(i + 4), vfmaq_f32(d1, q1, s_vec));
            vst1q_f32(dst_ptr.add(i + 8), vfmaq_f32(d2, q2, s_vec));
            vst1q_f32(dst_ptr.add(i + 12), vfmaq_f32(d3, q3, s_vec));
            i += 16;
        }
        while i + 8 <= n {
            let b8 = vld1_u8(src_ptr.add(i));
            let u16_v = vmovl_u8(b8);
            let q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_v)));
            let q1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_v)));
            let d0 = vld1q_f32(dst_ptr.add(i));
            let d1 = vld1q_f32(dst_ptr.add(i + 4));
            vst1q_f32(dst_ptr.add(i), vfmaq_f32(d0, q0, s_vec));
            vst1q_f32(dst_ptr.add(i + 4), vfmaq_f32(d1, q1, s_vec));
            i += 8;
        }
    }
    while i < n {
        dst[i] = (src[i] as f32).mul_add(scale, dst[i]);
        i += 1;
    }
}

/// Fused `dst[i] += (src[i] as f32) * scale` across `dst.len() == src.len()`.
#[inline(always)]
pub fn accum_u8_scaled_simd<S: Simd>(simd: S, dst: &mut [f32], src: &[u8], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        let _ = simd;
        accum_u8_scaled_avx2(dst, src, scale);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let _ = simd;
        accum_u8_scaled_neon(dst, src, scale);
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        let lanes = core::mem::size_of::<S::f32s>() / core::mem::size_of::<f32>();
        let mut tmp = [0.0f32; 16];
        let (dst_head, dst_tail) = S::as_mut_simd_f32s(dst);
        let head_elems = dst_head.len() * lanes;
        let s_vec = simd.splat_f32s(scale);
        for (chunk_idx, acc) in dst_head.iter_mut().enumerate() {
            let base = chunk_idx * lanes;
            let slice = &src[base..base + lanes];
            for k in 0..lanes {
                tmp[k] = slice[k] as f32;
            }
            let q_vec = S::as_simd_f32s(&tmp[..lanes]).0[0];
            *acc = simd.mul_add_f32s(q_vec, s_vec, *acc);
        }
        for (d_val, &q_val) in dst_tail.iter_mut().zip(src[head_elems..].iter()) {
            *d_val = (q_val as f32).mul_add(scale, *d_val);
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline(always)]
fn init_from_bias_plus_u8_avx2(dst: &mut [f32], bias: &[f32], src: &[u8], scale: f32) {
    use core::arch::x86_64::*;
    let n = dst.len();
    let mut i = 0usize;
    unsafe {
        let s_vec = _mm256_set1_ps(scale);
        let dst_ptr = dst.as_mut_ptr();
        let b_ptr = bias.as_ptr();
        let src_ptr = src.as_ptr();
        while i + 16 <= n {
            let bytes0 = _mm_loadl_epi64(src_ptr.add(i) as *const __m128i);
            let bytes1 = _mm_loadl_epi64(src_ptr.add(i + 8) as *const __m128i);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes0));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes1));
            let pb0 = _mm256_loadu_ps(b_ptr.add(i));
            let pb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_fmadd_ps(q0, s_vec, pb0));
            _mm256_storeu_ps(dst_ptr.add(i + 8), _mm256_fmadd_ps(q1, s_vec, pb1));
            i += 16;
        }
        while i + 8 <= n {
            let bytes = _mm_loadl_epi64(src_ptr.add(i) as *const __m128i);
            let q = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
            let pb = _mm256_loadu_ps(b_ptr.add(i));
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_fmadd_ps(q, s_vec, pb));
            i += 8;
        }
    }
    while i < n {
        dst[i] = (src[i] as f32).mul_add(scale, bias[i]);
        i += 1;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn init_from_bias_plus_u8_neon(dst: &mut [f32], bias: &[f32], src: &[u8], scale: f32) {
    use core::arch::aarch64::*;
    let n = dst.len();
    let mut i = 0usize;
    unsafe {
        let s_vec = vdupq_n_f32(scale);
        let dst_ptr = dst.as_mut_ptr();
        let b_ptr = bias.as_ptr();
        let src_ptr = src.as_ptr();
        // Single-pass fused bias load + u8 widening FMA avoids a separate copy_from_slice pass.
        while i + 16 <= n {
            let b16 = vld1q_u8(src_ptr.add(i));
            let u16_lo = vmovl_u8(vget_low_u8(b16));
            let u16_hi = vmovl_u8(vget_high_u8(b16));

            let q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo)));
            let q1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo)));
            let q2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi)));
            let q3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi)));

            let pb0 = vld1q_f32(b_ptr.add(i));
            let pb1 = vld1q_f32(b_ptr.add(i + 4));
            let pb2 = vld1q_f32(b_ptr.add(i + 8));
            let pb3 = vld1q_f32(b_ptr.add(i + 12));

            vst1q_f32(dst_ptr.add(i), vfmaq_f32(pb0, q0, s_vec));
            vst1q_f32(dst_ptr.add(i + 4), vfmaq_f32(pb1, q1, s_vec));
            vst1q_f32(dst_ptr.add(i + 8), vfmaq_f32(pb2, q2, s_vec));
            vst1q_f32(dst_ptr.add(i + 12), vfmaq_f32(pb3, q3, s_vec));
            i += 16;
        }
        while i + 8 <= n {
            let b8 = vld1_u8(src_ptr.add(i));
            let u16_v = vmovl_u8(b8);
            let q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_v)));
            let q1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_v)));
            let pb0 = vld1q_f32(b_ptr.add(i));
            let pb1 = vld1q_f32(b_ptr.add(i + 4));
            vst1q_f32(dst_ptr.add(i), vfmaq_f32(pb0, q0, s_vec));
            vst1q_f32(dst_ptr.add(i + 4), vfmaq_f32(pb1, q1, s_vec));
            i += 8;
        }
    }
    while i < n {
        dst[i] = (src[i] as f32).mul_add(scale, bias[i]);
        i += 1;
    }
}

/// Fused `dst[i] = bias[i] + (src[i] as f32) * scale`.
#[inline(always)]
pub fn init_from_bias_plus_u8_simd<S: Simd>(
    simd: S,
    dst: &mut [f32],
    bias: &[f32],
    src: &[u8],
    scale: f32,
) {
    debug_assert_eq!(dst.len(), bias.len());
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        let _ = simd;
        init_from_bias_plus_u8_avx2(dst, bias, src, scale);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let _ = simd;
        init_from_bias_plus_u8_neon(dst, bias, src, scale);
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        dst.copy_from_slice(bias);
        accum_u8_scaled_simd(simd, dst, src, scale);
    }
}

/// Vectorized `dst[i] += val` (no-op if `val == 0.0`).
#[inline(always)]
pub fn add_scalar_simd<S: Simd>(simd: S, dst: &mut [f32], val: f32) {
    if val == 0.0 {
        return;
    }
    let (dst_head, dst_tail) = S::as_mut_simd_f32s(dst);
    let v_vec = simd.splat_f32s(val);
    for acc in dst_head.iter_mut() {
        *acc = simd.add_f32s(*acc, v_vec);
    }
    for d_val in dst_tail.iter_mut() {
        *d_val += val;
    }
}

/// Vectorized `dst[i] += src[i]`.
#[inline(always)]
pub fn accum_f32_slice_simd<S: Simd>(simd: S, dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    let (dst_head, dst_tail) = S::as_mut_simd_f32s(dst);
    let (src_head, src_tail) = S::as_simd_f32s(src);
    for (d_vec, &s_vec) in dst_head.iter_mut().zip(src_head.iter()) {
        *d_vec = simd.add_f32s(*d_vec, s_vec);
    }
    for (d_val, &s_val) in dst_tail.iter_mut().zip(src_tail.iter()) {
        *d_val += s_val;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulp::{Arch, WithSimd};

    struct TestAccum<'a> {
        dst: &'a mut [f32],
        src: &'a [u8],
        scale: f32,
        bias: f32,
    }

    impl WithSimd for TestAccum<'_> {
        type Output = ();
        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
            accum_u8_scaled_simd(simd, self.dst, self.src, self.scale);
            add_scalar_simd(simd, self.dst, self.bias);
        }
    }

    struct TestInitAndAdd<'a> {
        dst: &'a mut [f32],
        bias: &'a [f32],
        src: &'a [u8],
        scale: f32,
        delta: &'a [f32],
    }

    impl WithSimd for TestInitAndAdd<'_> {
        type Output = ();
        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
            init_from_bias_plus_u8_simd(simd, self.dst, self.bias, self.src, self.scale);
            accum_f32_slice_simd(simd, self.dst, self.delta);
        }
    }

    #[test]
    fn accum_u8_scaled_and_add_scalar_match_reference_across_widths() {
        let arch = Arch::new();
        for dim in [1usize, 7, 8, 15, 16, 17, 48, 320, 480] {
            let src: Vec<u8> = (0..dim).map(|i| ((i * 37 + 13) % 256) as u8).collect();
            let mut dst: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.25 - 1.0).collect();
            let mut expected = dst.clone();
            let scale = 0.015625f32;
            let bias = -0.375f32;
            for i in 0..dim {
                expected[i] = (src[i] as f32).mul_add(scale, expected[i]) + bias;
            }
            arch.dispatch(TestAccum {
                dst: &mut dst,
                src: &src,
                scale,
                bias,
            });
            for (got, want) in dst.iter().zip(expected.iter()) {
                assert!(
                    (got - want).abs() < 1e-5,
                    "dim={dim}: got {got}, want {want}"
                );
            }
        }
    }

    #[test]
    fn init_from_bias_plus_u8_and_accum_f32_match_reference() {
        let arch = Arch::new();
        for dim in [1usize, 7, 8, 15, 16, 17, 256] {
            let src: Vec<u8> = (0..dim).map(|i| ((i * 53 + 7) % 256) as u8).collect();
            let bias: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.1 - 0.5).collect();
            let delta: Vec<f32> = (0..dim).map(|i| (i as f32) * -0.05 + 0.2).collect();
            let mut dst = vec![0.0f32; dim];
            let scale = 0.02f32;
            arch.dispatch(TestInitAndAdd {
                dst: &mut dst,
                bias: &bias,
                src: &src,
                scale,
                delta: &delta,
            });
            for i in 0..dim {
                let want = (src[i] as f32).mul_add(scale, bias[i]) + delta[i];
                assert!(
                    (dst[i] - want).abs() < 1e-5,
                    "dim={dim} i={i}: got {}, want {want}",
                    dst[i]
                );
            }
        }
    }
}
