use rayon::prelude::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierSpec {
    pub vocab_size: usize,
    pub num_shards: usize,
    pub col_low: usize,
    pub col_high: usize,
}

#[derive(Clone, Debug)]
pub struct TierLayout {
    pub tiers: Vec<TierSpec>,
    pub total_vocab: usize,
    pub tier_lows: Vec<usize>,
    pub tier_bag_starts: Vec<usize>,
    pub total_bags: usize,
}

impl TierLayout {
    /// Build from `(vocab_size, num_shards)` tuples ordered most-frequent tier `0`
    /// to rarest tier `T - 1`, matching `luxical.sparse_to_dense.tier_index_ranges`.
    pub fn new(raw_tiers: &[(usize, usize)]) -> Result<Self, String> {
        if raw_tiers.is_empty() {
            return Err("embedding_tiers must contain at least one tier.".to_string());
        }
        let mut total_vocab = 0usize;
        for &(v, s) in raw_tiers {
            if v == 0 || s == 0 {
                return Err("EmbeddingTierSpec vocab_size and num_shards must be >= 1.".to_string());
            }
            total_vocab = total_vocab
                .checked_add(v)
                .ok_or_else(|| "Total tier vocab_size overflowed usize.".to_string())?;
        }

        let mut cursor = total_vocab;
        let mut tiers = Vec::with_capacity(raw_tiers.len());
        let mut tier_lows = Vec::with_capacity(raw_tiers.len());
        let mut tier_bag_starts: Vec<usize> = Vec::with_capacity(raw_tiers.len() + 1);
        tier_bag_starts.push(0);

        for &(vocab_size, num_shards) in raw_tiers {
            let col_low = cursor - vocab_size;
            let col_high = cursor;
            cursor = col_low;
            tiers.push(TierSpec {
                vocab_size,
                num_shards,
                col_low,
                col_high,
            });
            tier_lows.push(col_low);
            let next_bag = tier_bag_starts
                .last()
                .unwrap()
                .checked_add(num_shards)
                .ok_or_else(|| "Total tier num_shards overflowed usize.".to_string())?;
            tier_bag_starts.push(next_bag);
        }

        let total_bags = *tier_bag_starts.last().unwrap();
        Ok(Self {
            tiers,
            total_vocab,
            tier_lows,
            tier_bag_starts,
            total_bags,
        })
    }

    #[inline(always)]
    pub fn num_tiers(&self) -> usize {
        self.tiers.len()
    }

    /// Resolve a global vocab index in `[0, total_vocab)` to `(tier_idx, local_idx, shard)`.
    #[inline(always)]
    pub fn resolve(&self, global_idx: usize) -> (usize, usize, usize) {
        let mut t = 0usize;
        while global_idx < unsafe { *self.tier_lows.get_unchecked(t) } {
            t += 1;
        }
        let tier = unsafe { self.tiers.get_unchecked(t) };
        let local_idx = global_idx - tier.col_low;
        let shard = if tier.num_shards > 1 {
            local_idx % tier.num_shards
        } else {
            0
        };
        (t, local_idx, shard)
    }
}

/// Validate a CSR-style offset array: non-empty, non-negative, monotonically
/// non-decreasing, and bounded above by `max_len`.
pub fn validate_offsets(offsets: &[i64], max_len: usize, name: &str) -> Result<(), String> {
    if offsets.is_empty() {
        return Err(format!("{name} must have length >= 1."));
    }
    let max_i64 = max_len as i64;
    let mut prev = offsets[0];
    if prev < 0 || prev > max_i64 {
        return Err(format!("{name}[0] = {prev} out of bounds [0, {max_len}]."));
    }
    for (i, &cur) in offsets.iter().enumerate().skip(1) {
        if cur < prev || cur > max_i64 {
            return Err(format!(
                "{name}[{i}] = {cur} invalid (prev = {prev}, max = {max_len})."
            ));
        }
        prev = cur;
    }
    Ok(())
}

/// Output of parallel CSR sharding across `T >= 1` frequency tiers.
pub struct ShardedCsrBuffers {
    pub flat_indices: Vec<i64>,
    pub flat_values: Vec<f32>,
    pub flat_offsets: Vec<i64>,
    pub tier_nnz_starts: Vec<usize>,
    pub tier_offset_starts: Vec<usize>,
}

/// Row-oriented sparse source for parallel tier+shard packing.
pub trait SparseRowSource: Sync {
    fn num_rows(&self) -> usize;
    fn for_each_entry(&self, row: usize, f: impl FnMut(i64, f32));
}

impl SparseRowSource for [Vec<(u32, f32)>] {
    #[inline]
    fn num_rows(&self) -> usize {
        self.len()
    }

    #[inline]
    fn for_each_entry(&self, row: usize, mut f: impl FnMut(i64, f32)) {
        for &(idx, val) in &self[row] {
            f(idx as i64, val);
        }
    }
}

struct CsrRowSource<'a> {
    indptr: &'a [i64],
    indices: &'a [i64],
    values: &'a [f32],
}

impl SparseRowSource for CsrRowSource<'_> {
    #[inline]
    fn num_rows(&self) -> usize {
        self.indptr.len() - 1
    }

    #[inline]
    fn for_each_entry(&self, row: usize, mut f: impl FnMut(i64, f32)) {
        let start = self.indptr[row] as usize;
        let end = self.indptr[row + 1] as usize;
        for p in start..end {
            f(self.indices[p], self.values[p]);
        }
    }
}

/// Shared two-pass parallel prefix-sum + scatter packing any `SparseRowSource`
/// across `T >= 1` frequency tiers and per-tier modulo shards.
pub fn pack_sharded_csr<R: SparseRowSource + ?Sized>(
    rows: &R,
    layout: &TierLayout,
) -> Result<ShardedCsrBuffers, String> {
    let batch_size = rows.num_rows();
    let num_tiers = layout.num_tiers();
    let total_bags = layout.total_bags;

    let mut tier_offset_starts = vec![0usize; num_tiers + 1];
    for (t, tier) in layout.tiers.iter().enumerate() {
        let bags = batch_size
            .checked_mul(tier.num_shards)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| tier_offset_starts[t].checked_add(n))
            .ok_or_else(|| "Tier offset buffer size overflowed usize.".to_string())?;
        tier_offset_starts[t + 1] = bags;
    }

    if batch_size == 0 {
        return Ok(ShardedCsrBuffers {
            flat_indices: Vec::new(),
            flat_values: Vec::new(),
            flat_offsets: vec![0i64; tier_offset_starts[num_tiers]],
            tier_nnz_starts: vec![0usize; num_tiers + 1],
            tier_offset_starts,
        });
    }

    let mut row_tier_counts = vec![0usize; batch_size * num_tiers];
    let mut row_bag_counts = vec![0usize; batch_size * total_bags];
    let total_vocab = layout.total_vocab as i64;

    row_tier_counts
        .par_chunks_mut(num_tiers)
        .zip(row_bag_counts.par_chunks_mut(total_bags))
        .enumerate()
        .try_for_each(|(row, (t_counts, b_counts))| -> Result<(), String> {
            let mut out_of_bounds = false;
            rows.for_each_entry(row, |idx_i64, _| {
                if idx_i64 < 0 || idx_i64 >= total_vocab {
                    out_of_bounds = true;
                    return;
                }
                let (t, _local_idx, shard) = layout.resolve(idx_i64 as usize);
                t_counts[t] += 1;
                b_counts[layout.tier_bag_starts[t] + shard] += 1;
            });
            if out_of_bounds {
                return Err("CSR column indices out of vocabulary bounds.".to_string());
            }
            Ok(())
        })?;

    let mut row_tier_bases = vec![0usize; batch_size * num_tiers];
    let mut tier_nnz_starts = vec![0usize; num_tiers + 1];
    let mut flat_offsets = vec![0i64; tier_offset_starts[num_tiers]];
    for t in 0..num_tiers {
        flat_offsets[tier_offset_starts[t]] = 0;
        let mut acc = 0usize;
        for row in 0..batch_size {
            row_tier_bases[row * num_tiers + t] = acc;
            acc += row_tier_counts[row * num_tiers + t];
        }
        tier_nnz_starts[t + 1] = tier_nnz_starts[t] + acc;
    }

    let total_nnz = tier_nnz_starts[num_tiers];
    let mut flat_indices = vec![0i64; total_nnz];
    let mut flat_values = vec![0f32; total_nnz];

    let flat_idx_addr = flat_indices.as_mut_ptr() as usize;
    let flat_val_addr = flat_values.as_mut_ptr() as usize;
    let flat_off_addr = flat_offsets.as_mut_ptr() as usize;

    (0..batch_size).into_par_iter().for_each_init(
        || vec![0usize; total_bags],
        |heads, row| {
            let b_counts = &row_bag_counts[row * total_bags..(row + 1) * total_bags];
            for t in 0..num_tiers {
                let s_t = layout.tiers[t].num_shards;
                let bag_base = layout.tier_bag_starts[t];
                let off_base = tier_offset_starts[t] + row * s_t;
                let global_start = tier_nnz_starts[t];
                let mut local_running = row_tier_bases[row * num_tiers + t];
                for shard in 0..s_t {
                    let b = bag_base + shard;
                    heads[b] = global_start + local_running;
                    local_running += b_counts[b];
                    unsafe {
                        *(flat_off_addr as *mut i64).add(off_base + shard + 1) =
                            local_running as i64;
                    }
                }
            }

            rows.for_each_entry(row, |idx_i64, val| {
                let (t, local_idx, shard) = layout.resolve(idx_i64 as usize);
                let b = layout.tier_bag_starts[t] + shard;
                let pos = heads[b];
                heads[b] = pos + 1;
                unsafe {
                    *(flat_idx_addr as *mut i64).add(pos) = local_idx as i64;
                    *(flat_val_addr as *mut f32).add(pos) = val;
                }
            });
        },
    );

    Ok(ShardedCsrBuffers {
        flat_indices,
        flat_values,
        flat_offsets,
        tier_nnz_starts,
        tier_offset_starts,
    })
}

/// Partition a `B`-row CSR matrix across `T >= 1` tiers and per-tier modulo shards.
pub fn shard_csr_tiers(
    indptr: &[i64],
    indices: &[i64],
    values: &[f32],
    layout: &TierLayout,
) -> Result<ShardedCsrBuffers, String> {
    if indices.len() != values.len() {
        return Err("indices and values must have matching lengths.".to_string());
    }
    validate_offsets(indptr, indices.len(), "indptr")?;
    let source = CsrRowSource {
        indptr,
        indices,
        values,
    };
    pack_sharded_csr(&source, layout)
}

pub type GatheredTierCsr = (Vec<i64>, Vec<i64>, Vec<f32>);

/// Gather selected document rows from one sharded tier's `(offsets, indices, values)` into a
/// compact minibatch `(out_offsets, out_indices, out_values)`.
pub fn gather_sharded_rows(
    offsets: &[i64],
    indices: &[i64],
    values: &[f32],
    row_indices: &[i64],
    num_shards: usize,
) -> Result<GatheredTierCsr, String> {
    if num_shards == 0 {
        return Err("num_shards must be >= 1.".to_string());
    }
    if indices.len() != values.len() {
        return Err(format!(
            "indices length ({}) != values length ({}).",
            indices.len(),
            values.len()
        ));
    }
    validate_offsets(offsets, indices.len(), "offsets")?;
    let total_bags = offsets.len() - 1;
    if !total_bags.is_multiple_of(num_shards) {
        return Err(format!(
            "offsets bag count ({total_bags}) is not divisible by num_shards ({num_shards})."
        ));
    }
    let total_rows = total_bags / num_shards;

    let n_rows = row_indices.len();
    let mut total_nnz = 0usize;
    for &row in row_indices {
        if row < 0 || (row as usize) >= total_rows {
            return Err(format!(
                "row_indices entry {row} out of range for {total_rows} rows."
            ));
        }
        let bag_start = (row as usize) * num_shards;
        total_nnz += (offsets[bag_start + num_shards] - offsets[bag_start]) as usize;
    }

    let mut out_offsets = Vec::with_capacity(n_rows * num_shards + 1);
    let mut out_indices = Vec::with_capacity(total_nnz);
    let mut out_values = Vec::with_capacity(total_nnz);
    out_offsets.push(0i64);

    for &row in row_indices {
        let bag_start = (row as usize) * num_shards;
        let start = offsets[bag_start] as usize;
        let end = offsets[bag_start + num_shards] as usize;
        let row_cursor = out_indices.len() as i64;
        if end > start {
            out_indices.extend_from_slice(&indices[start..end]);
            out_values.extend_from_slice(&values[start..end]);
        }
        for shard in 0..num_shards {
            let delta = offsets[bag_start + shard + 1] - offsets[bag_start];
            out_offsets.push(row_cursor + delta);
        }
    }

    Ok((out_offsets, out_indices, out_values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tier_layout_ranges_and_resolve() {
        let layout = TierLayout::new(&[(3, 2), (4, 3), (5, 1)]).unwrap();
        assert_eq!(layout.total_vocab, 12);
        assert_eq!(layout.tiers[0].col_low, 9);
        assert_eq!(layout.tiers[0].col_high, 12);
        assert_eq!(layout.tiers[1].col_low, 5);
        assert_eq!(layout.tiers[1].col_high, 9);
        assert_eq!(layout.tiers[2].col_low, 0);
        assert_eq!(layout.tiers[2].col_high, 5);

        assert_eq!(layout.resolve(11), (0, 2, 0));
        assert_eq!(layout.resolve(10), (0, 1, 1));
        assert_eq!(layout.resolve(7), (1, 2, 2));
        assert_eq!(layout.resolve(0), (2, 0, 0));
    }

    #[test]
    fn test_shard_csr_tiers_exactness() {
        let layout = TierLayout::new(&[(4, 2), (6, 3)]).unwrap();
        let indptr = [0i64, 3, 3];
        let indices = [2i64, 7, 9];
        let values = [0.5f32, 0.7, 0.9];
        let out = shard_csr_tiers(&indptr, &indices, &values, &layout).unwrap();

        let t0_off = &out.flat_offsets[out.tier_offset_starts[0]..out.tier_offset_starts[1]];
        assert_eq!(t0_off, &[0, 0, 2, 2, 2]);
        let t0_idx = &out.flat_indices[out.tier_nnz_starts[0]..out.tier_nnz_starts[1]];
        assert_eq!(t0_idx, &[1, 3]);

        let t1_off = &out.flat_offsets[out.tier_offset_starts[1]..out.tier_offset_starts[2]];
        assert_eq!(t1_off, &[0, 0, 0, 1, 1, 1, 1]);
        let t1_idx = &out.flat_indices[out.tier_nnz_starts[1]..out.tier_nnz_starts[2]];
        assert_eq!(t1_idx, &[2]);
    }

    #[test]
    fn test_validate_offsets_rejects_malformed() {
        assert!(validate_offsets(&[], 10, "offsets").is_err());
        assert!(validate_offsets(&[-1, 2], 10, "offsets").is_err());
        assert!(validate_offsets(&[0, 5, 3], 10, "offsets").is_err());
        assert!(validate_offsets(&[0, 11], 10, "offsets").is_err());
        assert!(validate_offsets(&[0, 5, 10], 10, "offsets").is_ok());
    }

    #[test]
    fn test_tier_layout_rejects_overflow() {
        assert!(TierLayout::new(&[(usize::MAX, 1), (1, 1)]).is_err());
        assert!(TierLayout::new(&[(1, usize::MAX), (1, 1)]).is_err());
    }
}
