use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use rayon::prelude::*;

use crate::vocab::{
    fnv1a_hash_u32_slice, fnv1a_pad_empty, fnv1a_step_u32, EMPTY_TOKEN_VAL, FNV_OFFSET_BASIS_64,
};

/// High-bit shift used to assign n-gram hashes to shards independently of hash-table slot bits.
const SHARD_HASH_SHIFT: u32 = 40;

/// Counts below this threshold use an O(1) prefix-count index (`count_le`) instead of binary search.
const SMALL_COUNT_LIMIT: usize = 65_536;

const FIB_MULT_64: u64 = 0x9e37_79b9_7f4a_7c15;

/// Fast non-cryptographic hasher for `u64` keys that are already 64-bit FNV-1a hashes.
#[derive(Default)]
struct MixU64Hasher(u64);

impl Hasher for MixU64Hasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline(always)]
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("MixU64Hasher is only used with u64 keys");
    }

    #[inline(always)]
    fn write_u64(&mut self, val: u64) {
        self.0 = val.wrapping_mul(FIB_MULT_64);
    }
}

#[derive(Clone, Default)]
struct MixU64BuildHasher;

impl BuildHasher for MixU64BuildHasher {
    type Hasher = MixU64Hasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        MixU64Hasher(0)
    }
}

type FastU64Map<V> = HashMap<u64, V, MixU64BuildHasher>;

#[inline(always)]
pub fn shard_of_hash(hash: u64, num_shards: usize) -> usize {
    ((hash >> SHARD_HASH_SHIFT) % (num_shards as u64)) as usize
}

/// One independent Space-Saving summary shard.
///
/// Maintains `sorted_counts` in non-decreasing order so slot `0` is always the minimum-count
/// item for eviction. For counts `< SMALL_COUNT_LIMIT`, `count_le[c]` tracks the exact number
/// of slots with count `<= c`, giving O(1) bucket-boundary lookup without linked lists.
pub struct SpaceSavingShard {
    max_ngram_length: usize,
    num_slots: usize,
    hash_to_idx: FastU64Map<u32>,
    ngs: Vec<u32>,
    nghs: Vec<u64>,
    sorted_counts: Vec<i64>,
    count_le: Vec<usize>,
    collisions: u64,
}

impl SpaceSavingShard {
    pub fn new(num_slots: usize, max_ngram_length: usize) -> Self {
        Self {
            max_ngram_length,
            num_slots,
            hash_to_idx: FastU64Map::with_capacity_and_hasher(num_slots, MixU64BuildHasher),
            ngs: vec![EMPTY_TOKEN_VAL; num_slots * max_ngram_length],
            nghs: vec![0u64; num_slots],
            sorted_counts: vec![0i64; num_slots],
            count_le: vec![num_slots; SMALL_COUNT_LIMIT],
            collisions: 0,
        }
    }

    /// Find the rightmost index currently holding `count`, and update `count_le` for
    /// transitioning that single element from `count` to `count + 1`.
    #[inline(always)]
    fn advance_bucket_slot(&mut self, count: i64) -> usize {
        if (count as usize) < SMALL_COUNT_LIMIT {
            let c = count as usize;
            let new_idx = self.count_le[c] - 1;
            self.count_le[c] = new_idx;
            new_idx
        } else {
            self.sorted_counts.partition_point(|&x| x <= count) - 1
        }
    }

    #[inline]
    pub fn apply_ngram(&mut self, ng: &[u32], ngh: u64) {
        let width = self.max_ngram_length;
        if let Some(&idx_u32) = self.hash_to_idx.get(&ngh) {
            let current_idx = idx_u32 as usize;
            let cur_base = current_idx * width;
            if &self.ngs[cur_base..cur_base + width] != ng {
                self.collisions += 1;
                return;
            }

            let current_count = self.sorted_counts[current_idx];
            let new_idx = self.advance_bucket_slot(current_count);
            if new_idx != current_idx {
                let target_ngh = self.nghs[new_idx];
                let new_base = new_idx * width;
                for k in 0..width {
                    self.ngs.swap(cur_base + k, new_base + k);
                }
                self.nghs.swap(current_idx, new_idx);
                self.hash_to_idx.insert(target_ngh, current_idx as u32);
                self.hash_to_idx.insert(ngh, new_idx as u32);
            }
            self.sorted_counts[new_idx] = current_count + 1;
            return;
        }

        // Evict slot 0 (minimum count).
        let evict_count = self.sorted_counts[0];
        let evict_ngh = self.nghs[0];
        if evict_count > 0 {
            self.hash_to_idx.remove(&evict_ngh);
        }

        let new_idx = self.advance_bucket_slot(evict_count);
        let new_base = new_idx * width;

        // When evict_count > 0 every slot is occupied, so move the displaced item at
        // `new_idx` into slot 0. When evict_count == 0, slots 0..=new_idx are all empty.
        if evict_count > 0 && new_idx != 0 {
            let target_ngh = self.nghs[new_idx];
            self.ngs.copy_within(new_base..new_base + width, 0);
            self.nghs[0] = target_ngh;
            self.hash_to_idx.insert(target_ngh, 0);
        }

        self.ngs[new_base..new_base + width].copy_from_slice(ng);
        self.nghs[new_idx] = ngh;
        self.sorted_counts[new_idx] = evict_count + 1;
        self.hash_to_idx.insert(ngh, new_idx as u32);
    }

    pub fn update_batch_full(
        &mut self,
        flat_tokens: &[u32],
        doc_offsets: &[i64],
        shard_index: usize,
        num_shards: usize,
    ) -> Result<u64, String> {
        let width = self.max_ngram_length;
        let num_docs = doc_offsets.len().saturating_sub(1);
        let mut ng_buf = vec![EMPTY_TOKEN_VAL; width];
        let mut total_seen = 0u64;

        for doc in 0..num_docs {
            let start_tok = doc_offsets[doc] as usize;
            let end_tok = doc_offsets[doc + 1] as usize;
            let tokens = &flat_tokens[start_tok..end_tok];
            if tokens.contains(&EMPTY_TOKEN_VAL) {
                return Err("Input tokens contain reserved empty-token sentinel u32::MAX.".into());
            }
            let n = tokens.len();
            for pos in 0..n {
                let max_len = width.min(n - pos);
                total_seen += max_len as u64;
                let mut h = FNV_OFFSET_BASIS_64;
                for offset in 0..max_len {
                    h = fnv1a_step_u32(h, tokens[pos + offset]);
                    let rem = width - 1 - offset;
                    let full_h = fnv1a_pad_empty(h, rem);
                    if num_shards > 1 && shard_of_hash(full_h, num_shards) != shard_index {
                        continue;
                    }
                    let ngram_len = offset + 1;
                    ng_buf[..ngram_len].copy_from_slice(&tokens[pos..pos + ngram_len]);
                    ng_buf[ngram_len..].fill(EMPTY_TOKEN_VAL);
                    self.apply_ngram(&ng_buf, full_h);
                }
            }
        }
        Ok(total_seen)
    }

    pub fn update_batch_sampled(
        &mut self,
        flat_tokens: &[u32],
        doc_offsets: &[i64],
        sampled_flat_indices: &[i64],
        sampled_offsets: &[i64],
        shard_index: usize,
        num_shards: usize,
    ) -> Result<u64, String> {
        let width = self.max_ngram_length;
        let num_docs = doc_offsets.len().saturating_sub(1);
        let mut ng_buf = vec![EMPTY_TOKEN_VAL; width];
        let mut total_seen = 0u64;

        for doc in 0..num_docs {
            let start_tok = doc_offsets[doc] as usize;
            let end_tok = doc_offsets[doc + 1] as usize;
            let tokens = &flat_tokens[start_tok..end_tok];
            if tokens.contains(&EMPTY_TOKEN_VAL) {
                return Err("Input tokens contain reserved empty-token sentinel u32::MAX.".into());
            }
            let s_lo = sampled_offsets[doc] as usize;
            let s_hi = sampled_offsets[doc + 1] as usize;
            let sampled = &sampled_flat_indices[s_lo..s_hi];
            let mut s_pos = 0usize;
            let mut prev_idx = 0i64;
            let mut running_offset = 0i64;

            for ngram_len in 1..=width {
                if tokens.len() < ngram_len {
                    break;
                }
                let count_of_len = (tokens.len() - ngram_len + 1) as i64;
                let next_offset = running_offset + count_of_len;
                while s_pos < sampled.len() && sampled[s_pos] < next_offset {
                    let sampled_idx = sampled[s_pos];
                    if sampled_idx < running_offset || sampled_idx < prev_idx {
                        return Err(
                            "sampled_flat_indices must be non-negative and sorted per document."
                                .into(),
                        );
                    }
                    prev_idx = sampled_idx;
                    let doc_pos = (sampled_idx - running_offset) as usize;
                    s_pos += 1;
                    total_seen += 1;
                    ng_buf[..ngram_len].copy_from_slice(&tokens[doc_pos..doc_pos + ngram_len]);
                    ng_buf[ngram_len..].fill(EMPTY_TOKEN_VAL);
                    let full_h = fnv1a_hash_u32_slice(&ng_buf);
                    if num_shards > 1 && shard_of_hash(full_h, num_shards) != shard_index {
                        continue;
                    }
                    self.apply_ngram(&ng_buf, full_h);
                }
                running_offset = next_offset;
            }
            if s_pos != sampled.len() {
                return Err(
                    "sampled_flat_indices contains an out-of-bounds or unsorted index.".into(),
                );
            }
        }
        Ok(total_seen)
    }

    pub fn occupied_slice(&self) -> (&[u32], &[i64], u64) {
        let occupied = self.hash_to_idx.len();
        let first_kept = self.num_slots - occupied;
        (
            &self.ngs[first_kept * self.max_ngram_length..],
            &self.sorted_counts[first_kept..],
            self.collisions,
        )
    }
}

/// Multi-shard streaming Space-Saving summary engine.
pub struct SpaceSavingEngine {
    max_ngram_length: usize,
    shards: Vec<SpaceSavingShard>,
    total_ngrams_seen: u64,
}

impl SpaceSavingEngine {
    pub fn new(
        max_ngram_length: usize,
        num_top_items: usize,
        num_shards: usize,
    ) -> Result<Self, String> {
        if max_ngram_length == 0 {
            return Err("`max_ngram_length` must be at least 1.".into());
        }
        if num_shards == 0 {
            return Err("`num_shards` must be at least 1.".into());
        }
        if num_top_items < num_shards {
            return Err("`num_top_items` must be at least `num_shards`.".into());
        }
        let base_slots = num_top_items / num_shards;
        let extra_slots = num_top_items % num_shards;
        let max_slots_per_shard = base_slots + usize::from(extra_slots > 0);
        if max_slots_per_shard > u32::MAX as usize {
            return Err("Per-shard slot count must fit in u32.".into());
        }
        let shards = (0..num_shards)
            .map(|i| {
                let slots = base_slots + usize::from(i < extra_slots);
                SpaceSavingShard::new(slots, max_ngram_length)
            })
            .collect();
        Ok(Self {
            max_ngram_length,
            shards,
            total_ngrams_seen: 0,
        })
    }

    pub fn max_ngram_length(&self) -> usize {
        self.max_ngram_length
    }

    pub fn update_batch(
        &mut self,
        flat_tokens: &[u32],
        doc_offsets: &[i64],
        sampled: Option<(&[i64], &[i64])>,
    ) -> Result<(), String> {
        let num_shards = self.shards.len();
        let batch_seen = if num_shards == 1 {
            match sampled {
                None => self.shards[0].update_batch_full(flat_tokens, doc_offsets, 0, 1)?,
                Some((s_idx, s_off)) => self.shards[0].update_batch_sampled(
                    flat_tokens,
                    doc_offsets,
                    s_idx,
                    s_off,
                    0,
                    1,
                )?,
            }
        } else {
            let results: Result<Vec<u64>, String> = self
                .shards
                .par_iter_mut()
                .enumerate()
                .map(|(shard_idx, shard)| match sampled {
                    None => {
                        shard.update_batch_full(flat_tokens, doc_offsets, shard_idx, num_shards)
                    }
                    Some((s_idx, s_off)) => shard.update_batch_sampled(
                        flat_tokens,
                        doc_offsets,
                        s_idx,
                        s_off,
                        shard_idx,
                        num_shards,
                    ),
                })
                .collect();
            let seen_per_shard = results?;
            seen_per_shard[0]
        };
        self.total_ngrams_seen += batch_seen;
        Ok(())
    }

    /// Return `(flat_ngrams, counts, total_ngrams_seen, hash_collisions_skipped)` sorted
    /// in ascending count order.
    pub fn finish(&self) -> (Vec<u32>, Vec<i64>, u64, u64) {
        let width = self.max_ngram_length;
        if self.shards.len() == 1 {
            let (ngs, counts, collisions) = self.shards[0].occupied_slice();
            return (
                ngs.to_vec(),
                counts.to_vec(),
                self.total_ngrams_seen,
                collisions,
            );
        }

        let total_items: usize = self.shards.iter().map(|s| s.occupied_slice().1.len()).sum();
        let mut all_ngs = Vec::with_capacity(total_items * width);
        let mut all_counts = Vec::with_capacity(total_items);
        let mut total_collisions = 0u64;

        for shard in &self.shards {
            let (ngs, counts, collisions) = shard.occupied_slice();
            all_ngs.extend_from_slice(ngs);
            all_counts.extend_from_slice(counts);
            total_collisions += collisions;
        }

        let mut order: Vec<usize> = (0..total_items).collect();
        order.sort_by_key(|&i| all_counts[i]);

        let mut sorted_ngs = Vec::with_capacity(total_items * width);
        let mut sorted_counts = Vec::with_capacity(total_items);
        for i in order {
            sorted_ngs.extend_from_slice(&all_ngs[i * width..(i + 1) * width]);
            sorted_counts.push(all_counts[i]);
        }

        (
            sorted_ngs,
            sorted_counts,
            self.total_ngrams_seen,
            total_collisions,
        )
    }
}

/// Merge multiple `(flat_ngrams, counts)` summaries into the top `num_top_items` n-grams,
/// returning `(merged_flat_ngrams, merged_counts, collisions_skipped)` sorted by ascending count.
pub fn merge_ngram_summaries(
    summaries: &[(&[u32], &[i64])],
    width: usize,
    num_top_items: usize,
) -> (Vec<u32>, Vec<i64>, u64) {
    let estimated: usize = summaries.iter().map(|(_, c)| c.len()).sum();
    let mut hash_to_idx: FastU64Map<usize> =
        FastU64Map::with_capacity_and_hasher(estimated, MixU64BuildHasher);
    let mut merged_ngs: Vec<u32> = Vec::with_capacity(estimated * width);
    let mut merged_counts: Vec<i64> = Vec::with_capacity(estimated);
    let mut collisions = 0u64;

    for &(ngs_flat, counts) in summaries {
        for (i, &count) in counts.iter().enumerate() {
            let ng = &ngs_flat[i * width..(i + 1) * width];
            let ngh = fnv1a_hash_u32_slice(ng);
            if let Some(&idx) = hash_to_idx.get(&ngh) {
                if &merged_ngs[idx * width..(idx + 1) * width] != ng {
                    collisions += 1;
                    continue;
                }
                merged_counts[idx] += count;
            } else {
                let idx = merged_counts.len();
                hash_to_idx.insert(ngh, idx);
                merged_ngs.extend_from_slice(ng);
                merged_counts.push(count);
            }
        }
    }

    let n = merged_counts.len();
    let keep = num_top_items.min(n);
    if keep == 0 {
        return (Vec::new(), Vec::new(), collisions);
    }

    let mut order: Vec<usize> = (0..n).collect();
    if keep < n {
        let split = n - keep;
        order.select_nth_unstable_by_key(split, |&i| merged_counts[i]);
        order.drain(0..split);
    }
    order.sort_by_key(|&i| merged_counts[i]);

    let mut out_ngs = Vec::with_capacity(keep * width);
    let mut out_counts = Vec::with_capacity(keep);
    for i in order {
        out_ngs.extend_from_slice(&merged_ngs[i * width..(i + 1) * width]);
        out_counts.push(merged_counts[i]);
    }
    (out_ngs, out_counts, collisions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_space_saving_basic_and_count_le_invariant() {
        let mut engine = SpaceSavingEngine::new(2, 10, 1).unwrap();
        let tokens = [1u32, 2, 3, 1, 2, 4, 1, 2, 3, 5, 6, 7];
        let offsets = [0i64, 6, 12];
        engine.update_batch(&tokens, &offsets, None).unwrap();

        // Verify count_le matches brute-force partition_point on the shard.
        let shard = &engine.shards[0];
        for c in 0..10 {
            let expected = shard.sorted_counts.partition_point(|&x| x <= c as i64);
            assert_eq!(shard.count_le[c], expected);
        }

        let (ngs, counts, seen, collisions) = engine.finish();
        assert_eq!(seen, 22);
        assert_eq!(collisions, 0);
        assert_eq!(counts.len(), 10);
        assert_eq!(ngs.len(), 20);
        assert!(counts.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn test_space_saving_eviction_and_reinsertion() {
        let mut engine = SpaceSavingEngine::new(1, 2, 1).unwrap();
        let tokens = [1u32, 1, 2, 3, 2];
        let offsets = [0i64, 5];
        engine.update_batch(&tokens, &offsets, None).unwrap();
        let (ngs, counts, seen, _) = engine.finish();
        assert_eq!(seen, 5);
        assert_eq!(ngs, vec![1, 2]);
        assert_eq!(counts, vec![2, 3]);
    }

    #[test]
    fn test_space_saving_sharded_matches_batch_invariance() {
        let tokens: Vec<u32> = (0..60).chain(0..60).chain(0..60).collect();
        let mut single_batch = SpaceSavingEngine::new(2, 40, 3).unwrap();
        single_batch
            .update_batch(&tokens, &[0, 60, 120, 180], None)
            .unwrap();

        let mut multi_batch = SpaceSavingEngine::new(2, 40, 3).unwrap();
        multi_batch
            .update_batch(&tokens[0..60], &[0, 60], None)
            .unwrap();
        multi_batch
            .update_batch(&tokens[60..120], &[0, 60], None)
            .unwrap();
        multi_batch
            .update_batch(&tokens[120..180], &[0, 60], None)
            .unwrap();

        assert_eq!(single_batch.finish(), multi_batch.finish());
    }

    #[test]
    fn test_merge_ngram_summaries_combines_and_truncates() {
        let ngs1 = [1u32, 2, 3, 4, 5, 6];
        let c1 = [10i64, 5, 1];
        let ngs2 = [3u32, 4, 7, 8];
        let c2 = [7i64, 20];
        let (out_ngs, out_counts, collisions) =
            merge_ngram_summaries(&[(&ngs1, &c1), (&ngs2, &c2)], 2, 2);
        assert_eq!(collisions, 0);
        assert_eq!(out_counts, vec![12, 20]);
        assert_eq!(out_ngs, vec![3, 4, 7, 8]);
    }

    #[test]
    fn test_space_saving_sampled_updates_and_collisions() {
        let mut shard = SpaceSavingShard::new(4, 2);
        // Synthetic collision: two different n-grams inserted with identical hash.
        shard.apply_ngram(&[10, 20], 0xdead_beef);
        shard.apply_ngram(&[30, 40], 0xdead_beef);
        let (_, counts, collisions) = shard.occupied_slice();
        assert_eq!(collisions, 1);
        assert_eq!(counts, &[1]);

        // Sampled updates only count the sampled occurrences.
        let mut engine = SpaceSavingEngine::new(2, 10, 2).unwrap();
        let tokens = [1u32, 2, 3, 4];
        let doc_offsets = [0i64, 4];
        // For len 4, max_ngram_length=2: unigrams are indices 0..4, bigrams are 4..7.
        // Pick unigram at 0 ([1, MAX]) and bigram at 5 ([2, 3]).
        let sampled_idx = [0i64, 5];
        let sampled_off = [0i64, 2];
        engine
            .update_batch(&tokens, &doc_offsets, Some((&sampled_idx, &sampled_off)))
            .unwrap();
        let (ngs, counts, seen, collisions) = engine.finish();
        assert_eq!(seen, 2);
        assert_eq!(collisions, 0);
        assert_eq!(counts, vec![1, 1]);
        assert_eq!(ngs.len(), 4);
    }

    #[test]
    fn test_space_saving_rejects_invalid_sampled_indices() {
        let tokens = [1u32, 2, 3, 4];
        let doc_offsets = [0i64, 4];
        let sampled_off = [0i64, 2];

        // Negative index
        let mut engine = SpaceSavingEngine::new(2, 10, 1).unwrap();
        assert!(engine
            .update_batch(&tokens, &doc_offsets, Some((&[-1, 0], &sampled_off)))
            .is_err());

        // Unsorted within same ngram_len bucket
        let mut engine = SpaceSavingEngine::new(2, 10, 1).unwrap();
        assert!(engine
            .update_batch(&tokens, &doc_offsets, Some((&[2, 1], &sampled_off)))
            .is_err());

        // Unsorted across ngram_len buckets
        let mut engine = SpaceSavingEngine::new(2, 10, 1).unwrap();
        assert!(engine
            .update_batch(&tokens, &doc_offsets, Some((&[5, 0], &sampled_off)))
            .is_err());

        // Out-of-bounds index (total ngrams for len 4, width 2 is 4 + 3 = 7)
        let mut engine = SpaceSavingEngine::new(2, 10, 1).unwrap();
        assert!(engine
            .update_batch(&tokens, &doc_offsets, Some((&[0, 7], &sampled_off)))
            .is_err());
    }

    #[test]
    fn test_space_saving_exceeds_small_count_limit() {
        let mut shard = SpaceSavingShard::new(3, 1);
        let h1 = fnv1a_hash_u32_slice(&[1]);
        let h2 = fnv1a_hash_u32_slice(&[2]);
        let h3 = fnv1a_hash_u32_slice(&[3]);

        let c1 = SMALL_COUNT_LIMIT + 4;
        let c2 = SMALL_COUNT_LIMIT + 1;
        for _ in 0..c2 {
            shard.apply_ngram(&[2], h2);
        }
        for _ in 0..c1 {
            shard.apply_ngram(&[1], h1);
        }
        shard.apply_ngram(&[3], h3);

        // Slot 0 has count 1 (token 3), slots 1 & 2 exceed SMALL_COUNT_LIMIT.
        assert_eq!(shard.count_le[0], 0);
        assert_eq!(shard.count_le[1], 1);
        assert_eq!(shard.count_le[SMALL_COUNT_LIMIT - 1], 1);

        let (ngs, counts, collisions) = shard.occupied_slice();
        assert_eq!(collisions, 0);
        assert_eq!(ngs, &[3, 2, 1]);
        assert_eq!(counts, &[1, c2 as i64, c1 as i64]);
    }
}
