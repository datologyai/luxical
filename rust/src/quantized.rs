use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use crate::simd::{accum_u8_scaled_simd, add_scalar_simd, prefetch_span};
use crate::tiers::validate_offsets;

struct ChunkKernel<'a> {
    qweight: &'a [u8],
    scales: &'a [f32],
    biases: &'a [f32],
    indices: &'a [i64],
    offsets: &'a [i64],
    weights: &'a [f32],
    num_rows: usize,
    dim: usize,
    bag_start: usize,
    out_chunk: &'a mut [f32],
}

impl WithSimd for ChunkKernel<'_> {
    type Output = Result<(), String>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let dim = self.dim;
        if dim == 0 {
            return Ok(());
        }
        let num_rows = self.num_rows;

        for (local_bag, dst) in self.out_chunk.chunks_exact_mut(dim).enumerate() {
            let bag_idx = self.bag_start + local_bag;
            let start = self.offsets[bag_idx] as usize;
            let end = self.offsets[bag_idx + 1] as usize;

            dst.fill(0.0);
            if start == end {
                continue;
            }

            let mut bias_acc = 0.0f32;
            for pos in start..end {
                let raw_idx = self.indices[pos];
                if raw_idx < 0 || (raw_idx as usize) >= num_rows {
                    return Err(format!(
                        "Embedding index {raw_idx} out of bounds for table with {num_rows} rows."
                    ));
                }
                let row_idx = raw_idx as usize;

                // Prefetch 2 entries ahead across the full row width (128B stride) so DRAM
                // fetches for wide head tiers (320-480B) overlap with two FMA iterations.
                if pos + 2 < end {
                    let next_raw = self.indices[pos + 2];
                    if next_raw >= 0 && (next_raw as usize) < num_rows {
                        let next_off = (next_raw as usize) * dim;
                        prefetch_span(self.qweight.as_ptr().wrapping_add(next_off), dim);
                    }
                }

                let w = self.weights[pos];
                let s = w * self.scales[row_idx];
                bias_acc += w * self.biases[row_idx];

                let row = &self.qweight[row_idx * dim..(row_idx + 1) * dim];
                accum_u8_scaled_simd(simd, dst, row, s);
            }

            add_scalar_simd(simd, dst, bias_acc);
        }

        Ok(())
    }
}

/// Asymmetric per-row `uint8` weighted `EmbeddingBag` (`mode="sum"`, `include_last_offset=True`).
///
/// For each bag `b` with entries `pos in offsets[b]..offsets[b + 1]`, computes:
/// `out[b, d] = sum_pos weights[pos] * (qweight[indices[pos], d] * scales[indices[pos]] + biases[indices[pos]])`.
#[allow(clippy::too_many_arguments)]
pub fn embedding_bag_u8_cpu(
    qweight: &[u8],
    num_rows: usize,
    dim: usize,
    scales: &[f32],
    biases: &[f32],
    indices: &[i64],
    offsets: &[i64],
    weights: &[f32],
) -> Result<Vec<f32>, String> {
    if qweight.len() != num_rows.saturating_mul(dim) {
        return Err(format!(
            "qweight length ({}) != num_rows ({num_rows}) * dim ({dim}).",
            qweight.len()
        ));
    }
    if scales.len() != num_rows {
        return Err(format!(
            "scales length ({}) != num_rows ({num_rows}).",
            scales.len()
        ));
    }
    if biases.len() != num_rows {
        return Err(format!(
            "biases length ({}) != num_rows ({num_rows}).",
            biases.len()
        ));
    }
    if indices.len() != weights.len() {
        return Err(format!(
            "indices length ({}) != weights length ({}).",
            indices.len(),
            weights.len()
        ));
    }
    validate_offsets(offsets, indices.len(), "offsets")?;

    let num_bags = offsets.len() - 1;
    let total_out = num_bags
        .checked_mul(dim)
        .ok_or_else(|| "Output size overflow in embedding_bag_u8_cpu.".to_string())?;
    let mut out = vec![0.0f32; total_out];
    if num_bags == 0 || dim == 0 {
        return Ok(out);
    }

    let arch = Arch::new();
    let num_threads = rayon::current_num_threads().max(1);
    let bags_per_chunk = (num_bags / (num_threads * 4)).clamp(16, 256);

    if num_bags <= bags_per_chunk || num_threads == 1 {
        arch.dispatch(ChunkKernel {
            qweight,
            scales,
            biases,
            indices,
            offsets,
            weights,
            num_rows,
            dim,
            bag_start: 0,
            out_chunk: &mut out,
        })?;
        return Ok(out);
    }

    let chunk_elems = bags_per_chunk * dim;
    out.par_chunks_mut(chunk_elems)
        .enumerate()
        .try_for_each(|(chunk_idx, out_chunk)| {
            arch.dispatch(ChunkKernel {
                qweight,
                scales,
                biases,
                indices,
                offsets,
                weights,
                num_rows,
                dim,
                bag_start: chunk_idx * bags_per_chunk,
                out_chunk,
            })
        })?;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_bag(
        qweight: &[u8],
        dim: usize,
        scales: &[f32],
        biases: &[f32],
        indices: &[i64],
        offsets: &[i64],
        weights: &[f32],
    ) -> Vec<f32> {
        let num_bags = offsets.len() - 1;
        let mut out = vec![0.0f32; num_bags * dim];
        for b in 0..num_bags {
            let start = offsets[b] as usize;
            let end = offsets[b + 1] as usize;
            for pos in start..end {
                let r = indices[pos] as usize;
                let w = weights[pos];
                let s = scales[r];
                let bias = biases[r];
                for d in 0..dim {
                    out[b * dim + d] += w * ((qweight[r * dim + d] as f32) * s + bias);
                }
            }
        }
        out
    }

    #[test]
    fn matches_scalar_reference_across_dims() {
        for &dim in &[1usize, 7, 16, 32, 48, 65, 96, 128] {
            let num_rows = 64;
            let qweight: Vec<u8> = (0..num_rows * dim)
                .map(|i| ((i * 37 + 11) % 256) as u8)
                .collect();
            let scales: Vec<f32> = (0..num_rows)
                .map(|r| 0.001 * ((r % 17) as f32 + 0.5))
                .collect();
            let biases: Vec<f32> = (0..num_rows).map(|r| -0.5 + 0.02 * (r as f32)).collect();
            // Include empty bags, single-item bags, and multi-item bags.
            let indices = vec![0, 5, 63, 12, 12, 7, 31, 0, 42];
            let weights = vec![0.5, 0.25, 0.75, 1.0, 0.5, -0.3, 0.8, 0.1, 0.9];
            let offsets = vec![0, 0, 3, 3, 5, 9, 9];

            let got = embedding_bag_u8_cpu(
                &qweight, num_rows, dim, &scales, &biases, &indices, &offsets, &weights,
            )
            .expect("kernel failed");
            let expected = reference_bag(
                &qweight, dim, &scales, &biases, &indices, &offsets, &weights,
            );

            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(expected.iter()) {
                assert!((g - e).abs() < 1e-5, "dim={dim}: got {g} != expected {e}");
            }
        }
    }

    #[test]
    fn handles_parallel_large_batch_and_oob_error() {
        let num_rows = 128;
        let dim = 96;
        let num_bags = 512;
        let qweight: Vec<u8> = (0..num_rows * dim).map(|i| (i % 251) as u8).collect();
        let scales: Vec<f32> = (0..num_rows).map(|r| 0.01 + 0.001 * r as f32).collect();
        let biases: Vec<f32> = (0..num_rows).map(|r| -0.25 + 0.005 * r as f32).collect();
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut offsets = vec![0i64];
        for b in 0..num_bags {
            let k = b % 7;
            for j in 0..k {
                indices.push(((b * 13 + j * 7) % num_rows) as i64);
                weights.push(1.0 / (k as f32));
            }
            offsets.push(indices.len() as i64);
        }

        let got = embedding_bag_u8_cpu(
            &qweight, num_rows, dim, &scales, &biases, &indices, &offsets, &weights,
        )
        .expect("parallel kernel failed");
        let expected = reference_bag(
            &qweight, dim, &scales, &biases, &indices, &offsets, &weights,
        );
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-5, "got {g} != expected {e}");
        }

        // Out-of-bounds index returns clean Err.
        let err = embedding_bag_u8_cpu(
            &qweight,
            num_rows,
            dim,
            &scales,
            &biases,
            &[num_rows as i64],
            &[0, 1],
            &[1.0],
        );
        assert!(err.is_err());
    }
}
