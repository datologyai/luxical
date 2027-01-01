//! Streaming CPU kernel for Luxical's bidirectional sequence encoder.
//!
//! # Lookup-Table Row Layout & Memory Design
//! Each vocabulary row in `qtable` packs `5 * D + 2` asymmetrically quantized `uint8` values:
//! `[a_fwd(D), b_fwd(D), r_fwd(1), a_bwd(D), b_bwd(D), r_bwd(1), q_doc(D)]`.
//! Co-locating `r_dir` right after `[a_dir, b_dir]` keeps each directional pass contiguous
//! (`2D + 1` bytes per token with zero cold cacheline miss on `r_dir`), and `uint8` keeps the
//! hot working set 4× smaller than `float32` so frequent n-grams stay L2/L3-resident.
//!
//! # Execution Strategy
//! - **Streaming two-pass scan**: builds the document mean query `q_doc` while resolving token
//!   n-gram matches once per document, then runs forward and backward scans with online
//!   log-sum-exp document-query pooling using pre-allocated per-worker scratch buffers.
//! - **Platform SIMD**: `u8 -> f32` dequantize-FMA uses shared AVX2+FMA / NEON widening
//!   primitives from `crate::simd`; pure `f32` recurrence and pooling math uses portable,
//!   safe `pulp::Simd` (which compiles directly to native AVX2+FMA / NEON vectors).
//! - **LPT work scheduling**: long documents dominate runtime, so multi-threaded batches sort
//!   documents by descending length into an atomic work queue to eliminate tail stragglers.

use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use crate::simd::{
    accum_f32_slice_simd, accum_u8_scaled_simd, add_scalar_simd, init_from_bias_plus_u8_simd,
    prefetch_span,
};
use crate::vocab::VocabTable;

const EXP_NEG_CUTOFF: f32 = -20.0;
const NORM_EPS: f32 = 1e-12;
const PREFETCH_AHEAD_Q: usize = 4;
const PREFETCH_AHEAD_SCAN: usize = 3;

#[inline(always)]
fn resolve_local_row(raw: i32, min_vidx: usize, qtable_rows: usize) -> Option<usize> {
    if raw >= 0 && (raw as usize) >= min_vidx {
        let local = (raw as usize) - min_vidx;
        if local < qtable_rows {
            return Some(local);
        }
    }
    None
}

/// Branchless Pade [7/6] tanh accurate to ~2e-6 across R.
#[inline(always)]
fn fast_tanh_f32(x: f32) -> f32 {
    let xc = x.clamp(-4.97, 4.97);
    let x2 = xc * xc;
    let num = xc * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    num / den
}

#[inline(always)]
fn fast_sigmoid_f32(x: f32) -> f32 {
    0.5 * (1.0 + fast_tanh_f32(0.5 * x))
}

/// Fast degree-4 polynomial `exp(x)` for `x <= 0` (accurate to `< 1e-3` relative on `[EXP_NEG_CUTOFF, 0]`).
#[inline(always)]
fn fast_exp_neg_f32(x: f32) -> f32 {
    if x <= EXP_NEG_CUTOFF {
        return 0.0;
    }
    const LOG2_E: f32 = core::f32::consts::LOG2_E;
    const LN_2: f32 = core::f32::consts::LN_2;
    let t = x * LOG2_E;
    let k = t.floor();
    let f = (t - k) * LN_2;
    let poly = (((0.041666668f32 * f + 0.16666667f32) * f + 0.5f32) * f + 1.0f32) * f + 1.0f32;
    let pow2 = f32::from_bits(((k as i32 + 127) as u32) << 23);
    poly * pow2
}

#[inline(always)]
fn fast_tanh_simd<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let lo = simd.splat_f32s(-4.97);
    let hi = simd.splat_f32s(4.97);
    let xc = simd.min_f32s(simd.max_f32s(x, lo), hi);
    let x2 = simd.mul_f32s(xc, xc);

    let c135135 = simd.splat_f32s(135135.0);
    let num_poly = simd.mul_add_f32s(
        x2,
        simd.mul_add_f32s(
            x2,
            simd.add_f32s(simd.splat_f32s(378.0), x2),
            simd.splat_f32s(17325.0),
        ),
        c135135,
    );
    let num = simd.mul_f32s(xc, num_poly);

    let den = simd.mul_add_f32s(
        x2,
        simd.mul_add_f32s(
            x2,
            simd.mul_add_f32s(x2, simd.splat_f32s(28.0), simd.splat_f32s(3150.0)),
            simd.splat_f32s(62370.0),
        ),
        c135135,
    );
    simd.div_f32s(num, den)
}

fn run_on_pool<R: Send, F: FnOnce() -> R + Send>(num_threads: usize, f: F) -> Result<R, String> {
    if num_threads == 0 {
        return Ok(f());
    }
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pool = {
        let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map
            .lock()
            .map_err(|_| "rayon pool cache lock poisoned".to_string())?;
        if let Some(existing) = guard.get(&num_threads) {
            Arc::clone(existing)
        } else {
            let built = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(num_threads)
                    .build()
                    .map_err(|err| format!("failed to build rayon pool: {err}"))?,
            );
            guard.insert(num_threads, Arc::clone(&built));
            built
        }
    };
    Ok(pool.install(f))
}

/// Fused recurrence + document-query pooling score dot-product step.
/// Rewrites `(1 - r) * h + r * (a * h + b)` as `(r * a + (1 - r)) * h + (r * b)` so `a_eff`
/// and `r * b` execute in parallel across native SIMD FMA pipelines via `pulp::Simd`.
#[inline(always)]
fn sequence_recurrence_step_simd<S: Simd>(
    simd: S,
    row_a: &[f32],
    row_b: &[f32],
    q_doc: &[f32],
    h: &mut [f32],
    r: f32,
    row_bias_acc: f32,
) -> f32 {
    let one_m_r = 1.0 - r;
    let r_vec = simd.splat_f32s(r);
    let omr_vec = simd.splat_f32s(one_m_r);
    let rb_vec = simd.splat_f32s(row_bias_acc);

    let (a_head, a_tail) = S::as_simd_f32s(row_a);
    let (b_head, b_tail) = S::as_simd_f32s(row_b);
    let (q_head, q_tail) = S::as_simd_f32s(q_doc);
    let (h_head, h_tail) = S::as_mut_simd_f32s(h);

    let mut score_vec = simd.splat_f32s(0.0);
    for i in 0..h_head.len() {
        let a = fast_tanh_simd(simd, simd.add_f32s(a_head[i], rb_vec));
        let b = simd.add_f32s(b_head[i], rb_vec);
        let hc = h_head[i];
        let a_eff = simd.mul_add_f32s(r_vec, a, omr_vec);
        let hn = simd.mul_add_f32s(a_eff, hc, simd.mul_f32s(r_vec, b));
        h_head[i] = hn;
        score_vec = simd.mul_add_f32s(hn, q_head[i], score_vec);
    }
    let mut score = simd.reduce_sum_f32s(score_vec);
    for i in 0..h_tail.len() {
        let a = fast_tanh_f32(a_tail[i] + row_bias_acc);
        let b = b_tail[i] + row_bias_acc;
        let a_eff = r.mul_add(a, one_m_r);
        let hn = a_eff.mul_add(h_tail[i], r * b);
        h_tail[i] = hn;
        score = hn.mul_add(q_tail[i], score);
    }
    score
}

#[inline(always)]
fn rescale_and_add_simd<S: Simd>(simd: S, h_acc: &mut [f32], h: &[f32], rescale: f32) {
    let rs_vec = simd.splat_f32s(rescale);
    let (acc_head, acc_tail) = S::as_mut_simd_f32s(h_acc);
    let (h_head, h_tail) = S::as_simd_f32s(h);
    for (acc, &hv) in acc_head.iter_mut().zip(h_head.iter()) {
        *acc = simd.mul_add_f32s(*acc, rs_vec, hv);
    }
    for (acc, &hv) in acc_tail.iter_mut().zip(h_tail.iter()) {
        *acc = acc.mul_add(rescale, hv);
    }
}

#[inline(always)]
fn axpy_simd<S: Simd>(simd: S, h_acc: &mut [f32], h: &[f32], w: f32) {
    let w_vec = simd.splat_f32s(w);
    let (acc_head, acc_tail) = S::as_mut_simd_f32s(h_acc);
    let (h_head, h_tail) = S::as_simd_f32s(h);
    for (acc, &hv) in acc_head.iter_mut().zip(h_head.iter()) {
        *acc = simd.mul_add_f32s(w_vec, hv, *acc);
    }
    for (acc, &hv) in acc_tail.iter_mut().zip(h_tail.iter()) {
        *acc = w.mul_add(hv, *acc);
    }
}

struct SequenceScratch {
    uni_local: Vec<i32>,
    multigram_vidx: Vec<i32>,
    multigram_offsets: Vec<u32>,
    multigram_hits: Vec<u32>,
    q_doc: Vec<f32>,
    row_dir: Vec<f32>,
    h: Vec<f32>,
    h_acc: Vec<f32>,
}

struct DocKernel<'a> {
    vocab: Option<&'a VocabTable>,
    vocab_max_ngram_length: usize,
    toks: &'a [u32],
    unigram_vidx: &'a [i32],
    qtable: &'a [u8],
    scales: &'a [f32],
    biases: &'a [f32],
    proj_bias: &'a [f32],
    oov_row: &'a [f32],
    d: usize,
    row_width: usize,
    qtable_rows: usize,
    min_vidx: usize,
    max_ngram_length: usize,
    scratch: &'a mut SequenceScratch,
    dst: &'a mut [f32],
}

impl WithSimd for DocKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let len = self.toks.len();
        let d = self.d;
        let row_width = self.row_width;
        let qtable_rows = self.qtable_rows;
        let min_vidx = self.min_vidx;
        let q_col_offset = 4 * d + 2;
        let vocab_size_uni = self.unigram_vidx.len();

        let eff_max_len = if self.max_ngram_length == 0 {
            self.vocab_max_ngram_length
        } else {
            self.max_ngram_length.min(self.vocab_max_ngram_length)
        };
        let multigram_stride = eff_max_len.saturating_sub(1);
        let use_multigrams = multigram_stride > 0 && self.vocab.is_some();
        if use_multigrams {
            let need = len * multigram_stride;
            if self.scratch.multigram_vidx.len() < need {
                self.scratch.multigram_vidx.resize(need, -1i32);
            }
            if let Some(vt) = self.vocab {
                vt.scan_positional_ngrams_all(
                    self.toks,
                    self.vocab_max_ngram_length,
                    eff_max_len,
                    &mut self.scratch.multigram_vidx[..need],
                );
            }
        }

        // Pre-resolve unigram and multi-token n-gram local row indices once before the 3 passes.
        if self.scratch.uni_local.len() < len {
            self.scratch.uni_local.resize(len, -1i32);
        }
        let uni_local = &mut self.scratch.uni_local[..len];
        for (pos, &tok_u32) in self.toks.iter().enumerate() {
            let tok = tok_u32 as usize;
            let raw = if tok < vocab_size_uni {
                self.unigram_vidx[tok]
            } else {
                -1
            };
            uni_local[pos] =
                resolve_local_row(raw, min_vidx, qtable_rows).map_or(-1, |local| local as i32);
        }

        if use_multigrams {
            self.scratch.multigram_offsets.clear();
            self.scratch.multigram_offsets.reserve(len + 1);
            self.scratch.multigram_hits.clear();
            self.scratch.multigram_offsets.push(0);
            for pos in 0..len {
                let base_mg = pos * multigram_stride;
                for len_idx in 0..multigram_stride {
                    let raw = self.scratch.multigram_vidx[base_mg + len_idx];
                    if let Some(local) = resolve_local_row(raw, min_vidx, qtable_rows) {
                        self.scratch.multigram_hits.push(local as u32);
                    }
                }
                self.scratch
                    .multigram_offsets
                    .push(self.scratch.multigram_hits.len() as u32);
            }
        }

        // Pass 0: exact mean-token document-query vector q_doc = normalize(sum_t W_q x_t) / sqrt(D).
        // Iterate multigram_hits linearly first, then uni_local in reverse so pos=0 stays hot in L2 for Pass 1.
        let q_doc = &mut self.scratch.q_doc;
        q_doc.fill(0.0);
        let oov_q = &self.oov_row[q_col_offset..row_width];
        let mut q_bias_acc = 0.0f32;
        if use_multigrams {
            let multigram_hits = &self.scratch.multigram_hits;
            let n_hits = multigram_hits.len();
            for i in 0..n_hits {
                if i + PREFETCH_AHEAD_Q < n_hits {
                    let next_l = multigram_hits[i + PREFETCH_AHEAD_Q] as usize;
                    let off = next_l * row_width + q_col_offset;
                    prefetch_span(self.qtable.as_ptr().wrapping_add(off), d);
                }
                let local = multigram_hits[i] as usize;
                let base = local * row_width + q_col_offset;
                accum_u8_scaled_simd(
                    simd,
                    q_doc,
                    &self.qtable[base..base + d],
                    self.scales[local],
                );
                q_bias_acc += self.biases[local];
            }
        }
        for pos in (0..len).rev() {
            if pos >= PREFETCH_AHEAD_Q {
                let next_u = uni_local[pos - PREFETCH_AHEAD_Q];
                if next_u >= 0 {
                    let off = (next_u as usize) * row_width + q_col_offset;
                    prefetch_span(self.qtable.as_ptr().wrapping_add(off), d);
                }
            }
            let u_local = uni_local[pos];
            if u_local >= 0 {
                let local = u_local as usize;
                let base = local * row_width + q_col_offset;
                accum_u8_scaled_simd(
                    simd,
                    q_doc,
                    &self.qtable[base..base + d],
                    self.scales[local],
                );
                q_bias_acc += self.biases[local];
            } else {
                accum_f32_slice_simd(simd, q_doc, oov_q);
            }
        }
        add_scalar_simd(simd, q_doc, q_bias_acc);
        let q_norm = q_doc
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            .sqrt()
            .max(NORM_EPS);
        let inv_q = 1.0 / (q_norm * (d as f32).sqrt());
        for v in q_doc.iter_mut() {
            *v *= inv_q;
        }

        // Pass 1 (forward) & Pass 2 (backward): read ONLY the active direction's 2D + 1 columns.
        let row_dir = &mut self.scratch.row_dir;
        let h = &mut self.scratch.h;
        let h_acc = &mut self.scratch.h_acc;
        let multigram_offsets = &self.scratch.multigram_offsets;
        let multigram_hits = &self.scratch.multigram_hits;

        for dir in 0..2usize {
            // Row layout: [0..2D]=ab_fwd, [2D]=r_fwd, [2D+1..4D+1]=ab_bwd, [4D+1]=r_bwd, [4D+2..5D+2]=q_doc.
            // Co-locating r_dir right after ab_dir avoids a cold cacheline miss on r_fwd in Pass 1.
            let off_ab = dir * (2 * d + 1);
            let off_r = off_ab + 2 * d;
            let pb_ab = &self.proj_bias[off_ab..off_ab + 2 * d];
            let pb_r = self.proj_bias[off_r];
            let oov_ab = &self.oov_row[off_ab..off_ab + 2 * d];
            let oov_r = self.oov_row[off_r];

            h.fill(0.0);
            h_acc.fill(0.0);
            let mut max_score = f32::NEG_INFINITY;
            let mut w_sum = 0.0f32;

            for step in 0..len {
                let pos = if dir == 0 { step } else { len - 1 - step };
                // Prefetch ahead along the active scan direction to overlap DRAM gather
                // latency for the next unigram's `2D + 1`-byte directional slice with FMA work.
                if step + PREFETCH_AHEAD_SCAN < len {
                    let next_pos = if dir == 0 {
                        step + PREFETCH_AHEAD_SCAN
                    } else {
                        len - 1 - (step + PREFETCH_AHEAD_SCAN)
                    };
                    let next_u = uni_local[next_pos];
                    if next_u >= 0 {
                        let base_p = self
                            .qtable
                            .as_ptr()
                            .wrapping_add((next_u as usize) * row_width + off_ab);
                        prefetch_span(base_p, 2 * d + 1);
                    }
                }

                let mut r_logit = pb_r;
                let mut row_bias_acc = 0.0f32;
                let u_local = uni_local[pos];
                if u_local >= 0 {
                    let local = u_local as usize;
                    let s = self.scales[local];
                    let b = self.biases[local];
                    let base = local * row_width;
                    init_from_bias_plus_u8_simd(
                        simd,
                        row_dir,
                        pb_ab,
                        &self.qtable[base + off_ab..base + off_ab + 2 * d],
                        s,
                    );
                    row_bias_acc += b;
                    r_logit += (self.qtable[base + off_r] as f32).mul_add(s, b);
                } else {
                    row_dir.copy_from_slice(pb_ab);
                    accum_f32_slice_simd(simd, row_dir, oov_ab);
                    r_logit += oov_r;
                }

                if use_multigrams {
                    let hs = multigram_offsets[pos] as usize;
                    let he = multigram_offsets[pos + 1] as usize;
                    for &ng_u32 in &multigram_hits[hs..he] {
                        let local = ng_u32 as usize;
                        let s = self.scales[local];
                        let b = self.biases[local];
                        let base = local * row_width;
                        accum_u8_scaled_simd(
                            simd,
                            row_dir,
                            &self.qtable[base + off_ab..base + off_ab + 2 * d],
                            s,
                        );
                        row_bias_acc += b;
                        r_logit += (self.qtable[base + off_r] as f32).mul_add(s, b);
                    }
                }

                let r = fast_sigmoid_f32(r_logit);
                let score = sequence_recurrence_step_simd(
                    simd,
                    &row_dir[..d],
                    &row_dir[d..2 * d],
                    q_doc,
                    h,
                    r,
                    row_bias_acc,
                );

                // Online numerically-stable log-sum-exp document-query pooling accumulation.
                // Contributions with `score - max_score <= -20` have weight `< 2e-9` (below f32
                // mantissa precision) so we skip touching `h_acc` on negligible steps.
                if step == 0 {
                    max_score = score;
                    w_sum = 1.0;
                    h_acc.copy_from_slice(h);
                } else if score > max_score {
                    let rescale = fast_exp_neg_f32(max_score - score);
                    w_sum = w_sum * rescale + 1.0;
                    rescale_and_add_simd(simd, h_acc, h, rescale);
                    max_score = score;
                } else {
                    let diff = score - max_score;
                    if diff > EXP_NEG_CUTOFF {
                        let w = fast_exp_neg_f32(diff);
                        w_sum += w;
                        axpy_simd(simd, h_acc, h, w);
                    }
                }
            }

            let inv_w = 1.0 / w_sum.max(NORM_EPS);
            let out_slice = &mut self.dst[dir * d..(dir + 1) * d];
            for c in 0..d {
                out_slice[c] = h_acc[c] * inv_w;
            }
        }
    }
}

/// Zero-allocation L1-streaming CPU kernel for the bidirectional sequence encoder
/// with document-query pooling over a precomputed asymmetric per-row `uint8` lookup table.
///
/// Table row layout (`row_width = 5 * D + 2`):
/// - `[0 .. D]`: `a_fwd_raw`
/// - `[D .. 2D]`: `b_fwd`
/// - `[2D]`: `r_fwd_logit`
/// - `[2D + 1 .. 3D + 1]`: `a_bwd_raw`
/// - `[3D + 1 .. 4D + 1]`: `b_bwd`
/// - `[4D + 1]`: `r_bwd_logit`
/// - `[4D + 2 .. 5D + 2]`: `q_doc` projection (`W_q @ emb_norm(v)`)
#[allow(clippy::too_many_arguments)]
pub fn sequence_encoder_ragged(
    vocab: Option<&VocabTable>,
    vocab_max_ngram_length: usize,
    total_vocab: usize,
    flat_tokens: &[u32],
    doc_offsets: &[i64],
    unigram_vidx: &[i32],
    qtable: &[u8],
    scales: &[f32],
    biases: &[f32],
    proj_bias: &[f32],
    oov_row: &[f32],
    state_dim: usize,
    max_ngram_length: usize,
    max_tokens: Option<usize>,
    num_threads: usize,
) -> Result<Vec<f32>, String> {
    if state_dim == 0 {
        return Err("state_dim must be >= 1.".to_string());
    }
    if let Some(mt) = max_tokens {
        if mt == 0 {
            return Err("max_tokens must be >= 1 when specified.".to_string());
        }
    }
    let scan_elems = 4 * state_dim + 2;
    let row_width = 5 * state_dim + 2;
    if proj_bias.len() != scan_elems {
        return Err(format!(
            "proj_bias length ({}) must equal 4*state_dim + 2 ({scan_elems}).",
            proj_bias.len()
        ));
    }
    if oov_row.len() != row_width {
        return Err(format!(
            "oov_row length ({}) must equal 5*state_dim + 2 ({row_width}).",
            oov_row.len()
        ));
    }
    if !qtable.len().is_multiple_of(row_width) {
        return Err(format!(
            "qtable length ({}) must be a multiple of 5*state_dim + 2 ({row_width}).",
            qtable.len()
        ));
    }
    let qtable_rows = qtable.len() / row_width;
    if qtable_rows > total_vocab {
        return Err(format!(
            "qtable rows ({qtable_rows}) cannot exceed total_vocab ({total_vocab})."
        ));
    }
    if scales.len() != qtable_rows || biases.len() != qtable_rows {
        return Err(format!(
            "scales ({}) and biases ({}) lengths must match qtable rows ({qtable_rows}).",
            scales.len(),
            biases.len()
        ));
    }

    let n_docs = doc_offsets.len().saturating_sub(1);
    let out_stride = 2 * state_dim;
    let mut out = vec![0.0f32; n_docs * out_stride];
    if n_docs == 0 {
        return Ok(out);
    }

    let d = state_dim;
    // vocabulary_ngrams is stored in ascending frequency order (row V - 1 most frequent),
    // so a capped table of qtable_rows < total_vocab covers global rows [min_vidx, total_vocab).
    let min_vidx = total_vocab - qtable_rows;
    let arch = Arch::new();

    let make_scratch = || SequenceScratch {
        uni_local: Vec::new(),
        multigram_vidx: Vec::new(),
        multigram_offsets: Vec::new(),
        multigram_hits: Vec::new(),
        q_doc: vec![0.0f32; d],
        row_dir: vec![0.0f32; 2 * d],
        h: vec![0.0f32; d],
        h_acc: vec![0.0f32; d],
    };

    let run_doc = |doc: usize, dst: &mut [f32], scratch: &mut SequenceScratch| {
        let raw_start = doc_offsets[doc] as usize;
        let raw_end = doc_offsets[doc + 1] as usize;
        let raw_len = raw_end - raw_start;
        let len = match max_tokens {
            Some(mt) => raw_len.min(mt),
            None => raw_len,
        };
        if len == 0 {
            return;
        }
        let toks = &flat_tokens[raw_start..raw_start + len];
        arch.dispatch(DocKernel {
            vocab,
            vocab_max_ngram_length,
            toks,
            unigram_vidx,
            qtable,
            scales,
            biases,
            proj_bias,
            oov_row,
            d,
            row_width,
            qtable_rows,
            min_vidx,
            max_ngram_length,
            scratch,
            dst,
        });
    };

    if n_docs == 1 || num_threads == 1 {
        let mut scratch = make_scratch();
        for (doc, dst) in out.chunks_exact_mut(out_stride).enumerate() {
            run_doc(doc, dst, &mut scratch);
        }
        return Ok(out);
    }

    // Longest-Processing-Time-first (LPT) dynamic work queue: eliminates tail-latency
    // straggler imbalance across threads on skewed document length distributions.
    let mut order: Vec<usize> = (0..n_docs).collect();
    order.sort_unstable_by(|&a, &b| {
        let la = (doc_offsets[a + 1] - doc_offsets[a]) as usize;
        let lb = (doc_offsets[b + 1] - doc_offsets[b]) as usize;
        let ca = max_tokens.map_or(la, |mt| la.min(mt));
        let cb = max_tokens.map_or(lb, |mt| lb.min(mt));
        cb.cmp(&ca)
    });

    #[derive(Clone, Copy)]
    struct SendMutPtr(*mut f32);
    // SAFETY: Each worker pops a strictly unique slot via AtomicUsize::fetch_add, and
    // `order` is a permutation of `0..n_docs`, so every `doc` slice is disjoint.
    unsafe impl Sync for SendMutPtr {}
    unsafe impl Send for SendMutPtr {}
    impl SendMutPtr {
        #[inline(always)]
        unsafe fn doc_slice<'a>(self, offset: usize, len: usize) -> &'a mut [f32] {
            unsafe { std::slice::from_raw_parts_mut(self.0.add(offset), len) }
        }
    }
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    let next_slot = std::sync::atomic::AtomicUsize::new(0);

    run_on_pool(num_threads, || {
        let workers = rayon::current_num_threads().min(n_docs);
        (0..workers).into_par_iter().for_each(|_| {
            let mut scratch = make_scratch();
            loop {
                let slot = next_slot.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if slot >= n_docs {
                    break;
                }
                let doc = order[slot];
                // SAFETY: `doc < n_docs` is unique across all workers; slice bounds are in `out`.
                let dst = unsafe { out_ptr.doc_slice(doc * out_stride, out_stride) };
                run_doc(doc, dst, &mut scratch);
            }
        });
    })?;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab::{hash_ngrams_parallel, EMPTY_TOKEN_VAL};

    fn quantize_rows_u8(rows: &[Vec<f32>]) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let mut qtable = Vec::new();
        let mut scales = Vec::with_capacity(rows.len());
        let mut biases = Vec::with_capacity(rows.len());
        for row in rows {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in row {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let scale = (mx - mn).max(1e-8) / 255.0;
            scales.push(scale);
            biases.push(mn);
            for &v in row {
                let q = ((v - mn) / scale).round().clamp(0.0, 255.0) as u8;
                qtable.push(q);
            }
        }
        (qtable, scales, biases)
    }

    #[test]
    fn test_sequence_encoder_matches_fp32_reference_with_oov_and_cap() {
        let d = 12usize;
        let row_width = 5 * d + 2;
        let scan_elems = 4 * d + 2;
        let max_len = 2usize;

        let vocab_ngrams: Vec<[u32; 2]> = vec![
            [9, EMPTY_TOKEN_VAL],
            [1, EMPTY_TOKEN_VAL],
            [2, EMPTY_TOKEN_VAL],
            [1, 2],
        ];
        let flat_ng: Vec<u32> = vocab_ngrams
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let keys = hash_ngrams_parallel(&flat_ng, vocab_ngrams.len(), max_len);
        let vals: Vec<u32> = (0..vocab_ngrams.len() as u32).collect();
        let vt = VocabTable::from_keys_and_vals(&keys, &vals).unwrap();

        let kept_rows: Vec<Vec<f32>> = (0..3)
            .map(|r| {
                (0..row_width)
                    .map(|c| ((r * 7 + c * 3) as f32 * 0.13).sin() * 0.5)
                    .collect()
            })
            .collect();
        let (qtable, scales, biases) = quantize_rows_u8(&kept_rows);
        let proj_bias: Vec<f32> = (0..scan_elems)
            .map(|c| (c as f32 * 0.07).cos() * 0.2)
            .collect();
        let oov_row: Vec<f32> = (0..row_width)
            .map(|c| (c as f32 * 0.11).sin() * 0.15)
            .collect();

        let unigram_vidx = vec![-1i32, 1, 2, -1];
        let flat_tokens = vec![1u32, 2, 99, 1, 2, 1, 2];
        let doc_offsets = vec![0i64, 3, 3, 7];

        let out = sequence_encoder_ragged(
            Some(&vt),
            max_len,
            vocab_ngrams.len(),
            &flat_tokens,
            &doc_offsets,
            &unigram_vidx,
            &qtable,
            &scales,
            &biases,
            &proj_bias,
            &oov_row,
            d,
            2,
            Some(3),
            0,
        )
        .unwrap();

        assert_eq!(out.len(), 3 * 2 * d);
        for c in 0..(2 * d) {
            assert_eq!(out[2 * d + c], 0.0);
        }

        let deq = |local: usize, c: usize| -> f32 {
            (qtable[local * row_width + c] as f32) * scales[local] + biases[local]
        };
        let mut pos_rows = vec![vec![0.0f32; row_width]; 3];
        for c in 0..row_width {
            pos_rows[0][c] = deq(0, c);
            pos_rows[1][c] = deq(1, c) + deq(2, c);
            pos_rows[2][c] = oov_row[c];
        }
        let mut q_ref = vec![0.0f32; d];
        for r in &pos_rows {
            for c in 0..d {
                q_ref[c] += r[scan_elems + c];
            }
        }
        let qn = q_ref.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut q_ref {
            *v /= qn * (d as f32).sqrt();
        }
        for dir in 0..2usize {
            let mut h = vec![0.0f32; d];
            let mut hs = Vec::new();
            let mut scores = Vec::new();
            for step in 0..3 {
                let pos = if dir == 0 { step } else { 2 - step };
                let off_a = dir * (2 * d + 1);
                let off_b = off_a + d;
                let off_r = off_a + 2 * d;
                let r = 1.0 / (1.0 + (-(proj_bias[off_r] + pos_rows[pos][off_r])).exp());
                let mut sc = 0.0f32;
                for c in 0..d {
                    let a = (proj_bias[off_a + c] + pos_rows[pos][off_a + c]).tanh();
                    let b = proj_bias[off_b + c] + pos_rows[pos][off_b + c];
                    h[c] = (1.0 - r) * h[c] + r * (a * h[c] + b);
                    sc += h[c] * q_ref[c];
                }
                hs.push(h.clone());
                scores.push(sc);
            }
            let ms = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - ms).exp()).collect();
            let esum: f32 = exps.iter().sum();
            for c in 0..d {
                let ref_val: f32 = (0..3).map(|t| (exps[t] / esum) * hs[t][c]).sum();
                assert!(
                    (out[dir * d + c] - ref_val).abs() < 1e-4,
                    "dir={dir} c={c}: got {} vs ref {ref_val}",
                    out[dir * d + c]
                );
            }
        }
    }

    #[test]
    fn test_sequence_encoder_validation_errors() {
        assert!(sequence_encoder_ragged(
            None,
            1,
            0,
            &[],
            &[0],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            0,
            1,
            None,
            0,
        )
        .is_err());

        assert!(sequence_encoder_ragged(
            None,
            1,
            1,
            &[],
            &[0],
            &[],
            &[0u8; 7],
            &[1.0],
            &[0.0],
            &[0.0; 6],
            &[0.0; 7],
            1,
            1,
            Some(0),
            0,
        )
        .is_err());

        assert!(sequence_encoder_ragged(
            None,
            1,
            1,
            &[],
            &[0],
            &[],
            &[0u8; 14],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[0.0; 6],
            &[0.0; 7],
            1,
            1,
            None,
            0,
        )
        .is_err());
    }
}
