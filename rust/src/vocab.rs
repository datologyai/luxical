use rayon::prelude::*;

pub const FNV_OFFSET_BASIS_64: u64 = 14_695_981_039_346_656_037;
pub const FNV_PRIME_64: u64 = 1_099_511_628_211;
pub const EMPTY_TOKEN_VAL: u32 = u32::MAX;

const FIB_MULT_64: u64 = 0x9e37_79b9_7f4a_7c15;
const PREFETCH_BATCH: usize = 32;

#[inline(always)]
pub fn fnv1a_step_u32(mut h: u64, tok: u32) -> u64 {
    let bytes = tok.to_le_bytes();
    h = (h ^ bytes[0] as u64).wrapping_mul(FNV_PRIME_64);
    h = (h ^ bytes[1] as u64).wrapping_mul(FNV_PRIME_64);
    h = (h ^ bytes[2] as u64).wrapping_mul(FNV_PRIME_64);
    h = (h ^ bytes[3] as u64).wrapping_mul(FNV_PRIME_64);
    h
}

#[inline(always)]
pub fn fnv1a_hash_u32_slice(tokens: &[u32]) -> u64 {
    let mut h = FNV_OFFSET_BASIS_64;
    for &tok in tokens {
        h = fnv1a_step_u32(h, tok);
    }
    h
}

#[inline(always)]
pub fn fnv1a_pad_empty(mut h: u64, remaining: usize) -> u64 {
    for _ in 0..remaining {
        h = fnv1a_step_u32(h, EMPTY_TOKEN_VAL);
    }
    h
}

/// Hash a 2D row-major array of `(num_ngrams, max_ngram_length)` `u32` tokens
/// into little-endian 64-bit FNV-1a hashes viewed as signed `i64`.
pub fn hash_ngrams_parallel(ngrams_flat: &[u32], num_rows: usize, width: usize) -> Vec<i64> {
    if num_rows == 0 {
        return Vec::new();
    }
    if width == 0 {
        return vec![FNV_OFFSET_BASIS_64 as i64; num_rows];
    }
    (0..num_rows)
        .into_par_iter()
        .map(|row| {
            let start = row * width;
            fnv1a_hash_u32_slice(&ngrams_flat[start..start + width]) as i64
        })
        .collect()
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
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

/// Cache-dense, read-only open-addressing hash table mapping 64-bit FNV-1a n-gram
/// hashes (`u64`) to vocabulary indices (`u32`).
///
/// Storing `keys` and `vals` in separate vectors ensures that the ~80–90% of
/// probes that miss only touch a single cache line in `keys`, never reading `vals`.
/// Key `0` is handled out-of-band via `zero_val` so `0` can serve as the empty
/// slot sentinel in `keys`.
pub struct VocabTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    shift: u32,
    zero_val: Option<u32>,
    len: usize,
}

impl VocabTable {
    pub fn from_keys_and_vals(keys_i64: &[i64], vals_u32: &[u32]) -> Result<Self, String> {
        if keys_i64.len() != vals_u32.len() {
            return Err(format!(
                "ngram_keys length ({}) != ngram_values length ({})",
                keys_i64.len(),
                vals_u32.len()
            ));
        }
        let n = keys_i64.len();
        // Target load factor <= 50% so misses terminate in ~1.25 probes on average.
        let capacity = (n.saturating_mul(2)).max(16).next_power_of_two();
        let mask = capacity - 1;
        let shift = 64 - capacity.trailing_zeros();

        let mut keys = vec![0u64; capacity];
        let mut vals = vec![0u32; capacity];
        let mut zero_val: Option<u32> = None;

        for (&k_i64, &v) in keys_i64.iter().zip(vals_u32.iter()) {
            let k = k_i64 as u64;
            if k == 0 {
                zero_val = Some(v);
                continue;
            }
            let mut slot = Self::slot_for(k, shift, mask);
            loop {
                let existing = keys[slot];
                if existing == 0 || existing == k {
                    keys[slot] = k;
                    vals[slot] = v;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }

        Ok(Self {
            keys,
            vals,
            mask,
            shift,
            zero_val,
            len: n,
        })
    }

    #[inline(always)]
    fn slot_for(key: u64, shift: u32, mask: usize) -> usize {
        ((key.wrapping_mul(FIB_MULT_64)) >> shift) as usize & mask
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn get(&self, key: u64) -> Option<u32> {
        if key == 0 {
            return self.zero_val;
        }
        let mut slot = Self::slot_for(key, self.shift, self.mask);
        loop {
            let k = unsafe { *self.keys.get_unchecked(slot) };
            if k == key {
                return Some(unsafe { *self.vals.get_unchecked(slot) });
            }
            if k == 0 {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get_with_initial_slot(&self, key: u64, initial_slot: usize) -> Option<u32> {
        if key == 0 {
            return self.zero_val;
        }
        let mut slot = initial_slot;
        loop {
            let k = unsafe { *self.keys.get_unchecked(slot) };
            if k == key {
                return Some(unsafe { *self.vals.get_unchecked(slot) });
            }
            if k == 0 {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// Scan all n-grams of length `1..=max_ngram_length` within `tokens` using
    /// batched software prefetching to hide DRAM latency on multi-million-entry tables.
    ///
    /// Calls `on_hit(vocab_idx)` for every matched n-gram occurrence.
    #[inline]
    pub fn scan_tokens<F>(&self, tokens: &[u32], max_ngram_length: usize, mut on_hit: F)
    where
        F: FnMut(u32),
    {
        let n = tokens.len();
        if n == 0 || max_ngram_length == 0 || self.len == 0 {
            return;
        }

        let mut hash_buf = [0u64; PREFETCH_BATCH];
        let mut slot_buf = [0usize; PREFETCH_BATCH];
        let mut count = 0usize;

        let keys_ptr = self.keys.as_ptr();
        let shift = self.shift;
        let mask = self.mask;

        for start in 0..n {
            let max_len = max_ngram_length.min(n - start);
            let mut h = FNV_OFFSET_BASIS_64;
            for offset in 0..max_len {
                let tok = unsafe { *tokens.get_unchecked(start + offset) };
                h = fnv1a_step_u32(h, tok);
                let rem = max_ngram_length - 1 - offset;
                let full_h = fnv1a_pad_empty(h, rem);
                let slot = Self::slot_for(full_h, shift, mask);

                hash_buf[count] = full_h;
                slot_buf[count] = slot;
                prefetch_read(unsafe { keys_ptr.add(slot) });
                count += 1;

                if count == PREFETCH_BATCH {
                    for j in 0..PREFETCH_BATCH {
                        if let Some(idx) = self.get_with_initial_slot(hash_buf[j], slot_buf[j]) {
                            on_hit(idx);
                        }
                    }
                    count = 0;
                }
            }
        }

        for j in 0..count {
            if let Some(idx) = self.get_with_initial_slot(hash_buf[j], slot_buf[j]) {
                on_hit(idx);
            }
        }
    }

    /// Position-aligned n-gram lookup for n-gram lengths `2..=eff_max_len` ending at each token position.
    /// Writes into `out_vidx` of length `tokens.len() * (eff_max_len - 1)` in row-major order
    /// `[pos * stride + (ngram_len - 2)]`, with `-1` on miss.
    #[inline]
    pub fn scan_positional_ngrams_all(
        &self,
        tokens: &[u32],
        vocab_max_ngram_length: usize,
        max_ngram_length: usize,
        out_vidx: &mut [i32],
    ) {
        let n = tokens.len();
        let eff_max_len = if max_ngram_length == 0 {
            vocab_max_ngram_length
        } else {
            max_ngram_length.min(vocab_max_ngram_length)
        };
        if n == 0 || eff_max_len < 2 || self.len == 0 {
            out_vidx.fill(-1);
            return;
        }
        let stride = eff_max_len - 1;
        debug_assert!(out_vidx.len() >= n * stride);
        out_vidx[..n * stride].fill(-1);

        let keys_ptr = self.keys.as_ptr();
        let shift = self.shift;
        let mask = self.mask;

        // Batch `PREFETCH_BATCH` open-addressed hash probes and prefetch `keys[slot]` ahead of
        // probing to hide DRAM latency across the multi-million-entry table. Results are indexed
        // by ending token position (`end_pos`) so each n-gram aligns causally with the token
        // that completes it.
        let mut hash_buf = [0u64; PREFETCH_BATCH];
        let mut slot_buf = [0usize; PREFETCH_BATCH];
        let mut out_idx_buf = [0usize; PREFETCH_BATCH];
        let mut count = 0usize;

        for start in 0..n {
            let max_len = eff_max_len.min(n - start);
            if max_len < 2 {
                continue;
            }
            let mut h =
                fnv1a_step_u32(FNV_OFFSET_BASIS_64, unsafe { *tokens.get_unchecked(start) });
            for offset in 1..max_len {
                let tok = unsafe { *tokens.get_unchecked(start + offset) };
                h = fnv1a_step_u32(h, tok);
                let rem = vocab_max_ngram_length - 1 - offset;
                let full_h = fnv1a_pad_empty(h, rem);
                let slot = Self::slot_for(full_h, shift, mask);
                let end_pos = start + offset;
                let len_idx = offset - 1;

                hash_buf[count] = full_h;
                slot_buf[count] = slot;
                out_idx_buf[count] = end_pos * stride + len_idx;
                prefetch_read(unsafe { keys_ptr.add(slot) });
                count += 1;

                if count == PREFETCH_BATCH {
                    for j in 0..PREFETCH_BATCH {
                        if let Some(idx) = self.get_with_initial_slot(hash_buf[j], slot_buf[j]) {
                            unsafe { *out_vidx.get_unchecked_mut(out_idx_buf[j]) = idx as i32 };
                        }
                    }
                    count = 0;
                }
            }
        }
        for j in 0..count {
            if let Some(idx) = self.get_with_initial_slot(hash_buf[j], slot_buf[j]) {
                unsafe { *out_vidx.get_unchecked_mut(out_idx_buf[j]) = idx as i32 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fnv1a_matches_python_reference() {
        // Python reference:
        // fnv1a_hash_array_to_int64(np.array([1, 2, 0xFFFFFFFF], dtype=np.uint32))
        let arr = [1u32, 2u32, EMPTY_TOKEN_VAL];
        let h_slice = fnv1a_hash_u32_slice(&arr);

        let mut h_manual = FNV_OFFSET_BASIS_64;
        for &tok in &arr {
            for b in tok.to_le_bytes() {
                h_manual ^= b as u64;
                h_manual = h_manual.wrapping_mul(FNV_PRIME_64);
            }
        }
        assert_eq!(h_slice, h_manual);

        // Incremental + pad must match full padded slice.
        let mut h_inc = FNV_OFFSET_BASIS_64;
        h_inc = fnv1a_step_u32(h_inc, 1);
        h_inc = fnv1a_step_u32(h_inc, 2);
        let h_padded = fnv1a_pad_empty(h_inc, 1);
        assert_eq!(h_padded, h_slice);
    }

    #[test]
    fn test_vocab_table_lookup_and_zero_key() {
        let keys = vec![0i64, 12345i64, -987654321i64];
        let vals = vec![0u32, 7u32, 42u32];
        let table = VocabTable::from_keys_and_vals(&keys, &vals).unwrap();
        assert_eq!(table.len(), 3);
        assert_eq!(table.get(0), Some(0));
        assert_eq!(table.get(12345u64), Some(7));
        assert_eq!(table.get(-987654321i64 as u64), Some(42));
        assert_eq!(table.get(999999u64), None);
    }

    #[test]
    fn test_scan_tokens_matches_brute_force() {
        let max_len = 3;
        let vocab: Vec<[u32; 3]> = vec![
            [1, EMPTY_TOKEN_VAL, EMPTY_TOKEN_VAL],
            [2, EMPTY_TOKEN_VAL, EMPTY_TOKEN_VAL],
            [1, 2, EMPTY_TOKEN_VAL],
            [2, 3, 1],
        ];
        let flat: Vec<u32> = vocab.iter().flat_map(|r| r.iter().copied()).collect();
        let keys = hash_ngrams_parallel(&flat, vocab.len(), max_len);
        let vals: Vec<u32> = (0..vocab.len() as u32).collect();
        let table = VocabTable::from_keys_and_vals(&keys, &vals).unwrap();

        let tokens = [1u32, 2, 3, 1, 2];
        let mut counts = vec![0u32; vocab.len()];
        table.scan_tokens(&tokens, max_len, |idx| counts[idx as usize] += 1);
        // [1]: 2x, [2]: 2x, [1,2]: 2x, [2,3,1]: 1x
        assert_eq!(counts, vec![2, 2, 2, 1]);
    }

    #[test]
    fn test_hash_ngrams_zero_width_returns_offset_basis_per_row() {
        let hashes = hash_ngrams_parallel(&[], 3, 0);
        assert_eq!(hashes, vec![FNV_OFFSET_BASIS_64 as i64; 3]);
        assert!(hash_ngrams_parallel(&[], 0, 0).is_empty());
    }

    #[test]
    fn test_scan_positional_ngrams_all_matches_positions() {
        let max_len = 3;
        let vocab: Vec<[u32; 3]> = vec![
            [1, EMPTY_TOKEN_VAL, EMPTY_TOKEN_VAL], // 0: unigram (ignored by ho scan)
            [1, 2, EMPTY_TOKEN_VAL],               // 1: bigram (1,2)
            [2, 3, EMPTY_TOKEN_VAL],               // 2: bigram (2,3)
            [1, 2, 3],                             // 3: trigram (1,2,3)
        ];
        let flat: Vec<u32> = vocab.iter().flat_map(|r| r.iter().copied()).collect();
        let keys = hash_ngrams_parallel(&flat, vocab.len(), max_len);
        let vals: Vec<u32> = (0..vocab.len() as u32).collect();
        let table = VocabTable::from_keys_and_vals(&keys, &vals).unwrap();

        let tokens = [1u32, 2, 3, 1, 2];
        let mut out = vec![0i32; tokens.len() * 2];
        table.scan_positional_ngrams_all(&tokens, max_len, 3, &mut out);
        // pos 0: [-1, -1]
        // pos 1: (1,2) -> 1, trigram -> -1
        // pos 2: (2,3) -> 2, (1,2,3) -> 3
        // pos 3: (3,1) -> -1, (2,3,1) -> -1
        // pos 4: (1,2) -> 1, (3,1,2) -> -1
        assert_eq!(out, vec![-1, -1, 1, -1, 2, 3, -1, -1, 1, -1]);

        // Clamped to max_ngram_length=2 (bigrams only)
        let mut out2 = vec![0i32; tokens.len()];
        table.scan_positional_ngrams_all(&tokens, max_len, 2, &mut out2);
        assert_eq!(out2, vec![-1, 1, 2, -1, 1]);

        // Empty input
        let mut empty: Vec<i32> = Vec::new();
        table.scan_positional_ngrams_all(&[], max_len, 3, &mut empty);
        assert!(empty.is_empty());
    }
}
