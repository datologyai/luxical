use rayon::prelude::*;

use crate::tiers::{pack_sharded_csr, ShardedCsrBuffers, TierLayout};
use crate::tokenizer::{ArrowTokenizer, TextBatch};
use crate::vocab::VocabTable;

const EMPTY_SLOT: u32 = u32::MAX;
const COUNT_MAP_MIX: u32 = 0x9e37_79b1;

/// Reusable per-thread open-addressing count map cleared via a dirty-slot list
/// in `O(unique_hits)` time rather than zeroing the entire backing buffer.
pub struct DocCountMap {
    keys: Vec<u32>,
    counts: Vec<u32>,
    dirty: Vec<usize>,
    mask: usize,
}

impl DocCountMap {
    pub fn new(initial_capacity: usize) -> Self {
        let cap = initial_capacity.max(64).next_power_of_two();
        Self {
            keys: vec![EMPTY_SLOT; cap],
            counts: vec![0u32; cap],
            dirty: Vec::with_capacity(256),
            mask: cap - 1,
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        for &slot in &self.dirty {
            unsafe {
                *self.keys.get_unchecked_mut(slot) = EMPTY_SLOT;
            }
        }
        self.dirty.clear();
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.dirty.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.dirty.is_empty()
    }

    #[inline(always)]
    pub fn increment(&mut self, key: u32) {
        if self.dirty.len() * 2 >= self.keys.len() {
            self.grow();
        }
        let mut slot = ((key.wrapping_mul(COUNT_MAP_MIX)) as usize) & self.mask;
        loop {
            let k = unsafe { *self.keys.get_unchecked(slot) };
            if k == key {
                unsafe {
                    let c = self.counts.get_unchecked_mut(slot);
                    *c = c.saturating_add(1);
                }
                return;
            }
            if k == EMPTY_SLOT {
                unsafe {
                    *self.keys.get_unchecked_mut(slot) = key;
                    *self.counts.get_unchecked_mut(slot) = 1;
                }
                self.dirty.push(slot);
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![EMPTY_SLOT; new_cap];
        let mut new_counts = vec![0u32; new_cap];
        let mut new_dirty = Vec::with_capacity(self.dirty.len() * 2);

        for &old_slot in &self.dirty {
            let key = self.keys[old_slot];
            let count = self.counts[old_slot];
            let mut slot = ((key.wrapping_mul(COUNT_MAP_MIX)) as usize) & new_mask;
            while new_keys[slot] != EMPTY_SLOT {
                slot = (slot + 1) & new_mask;
            }
            new_keys[slot] = key;
            new_counts[slot] = count;
            new_dirty.push(slot);
        }

        self.keys = new_keys;
        self.counts = new_counts;
        self.dirty = new_dirty;
        self.mask = new_mask;
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.dirty.iter().map(|&slot| unsafe {
            (
                *self.keys.get_unchecked(slot),
                *self.counts.get_unchecked(slot),
            )
        })
    }
}

/// Thread-local scratch state shared across Rayon workers.
struct WorkerScratch {
    tok_buf: Vec<tokenizers::pipeline::Token>,
    token_ids: Vec<u32>,
    counts: DocCountMap,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            tok_buf: Vec::with_capacity(512),
            token_ids: Vec::with_capacity(512),
            counts: DocCountMap::new(1024),
        }
    }
}

/// Convert deduplicated n-gram counts into L2-normalized TF-IDF `(vocab_idx, value)` pairs.
#[inline]
fn count_map_to_tfidf_entries(counts: &DocCountMap, idf_values: &[f32]) -> Vec<(u32, f32)> {
    if counts.is_empty() {
        return Vec::new();
    }
    let mut entries = Vec::with_capacity(counts.len());
    let mut norm_sq = 0.0f64;
    for (idx, count) in counts.iter() {
        let w = (count as f32) * unsafe { *idf_values.get_unchecked(idx as usize) };
        norm_sq += (w as f64) * (w as f64);
        entries.push((idx, w));
    }
    if norm_sq > 0.0 {
        let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
        for (_, w) in entries.iter_mut() {
            *w *= inv_norm;
        }
    }
    entries
}

pub type FlatTokens = (Vec<u32>, Vec<i64>);

/// Fused `texts -> ShardedCsrBuffers` across `T >= 1` tiers, optionally returning
/// the flattened `(flat_tokens, doc_offsets)` produced during tokenization.
#[allow(clippy::too_many_arguments)]
pub fn texts_to_sharded_csr_full(
    batch: &TextBatch,
    tokenizer: &ArrowTokenizer,
    vocab: &VocabTable,
    idf_values: &[f32],
    max_ngram_length: usize,
    layout: &TierLayout,
    add_special_tokens: bool,
    return_tokens: bool,
) -> Result<(ShardedCsrBuffers, Option<FlatTokens>), String> {
    let n = batch.len();
    if !return_tokens {
        let rows: Result<Vec<Vec<(u32, f32)>>, String> = (0..n)
            .into_par_iter()
            .map_init(WorkerScratch::new, |scratch, i| {
                let Some(text) = batch.get(i) else {
                    return Ok(Vec::new());
                };
                tokenizer.encode_into_ids(
                    text,
                    add_special_tokens,
                    &mut scratch.tok_buf,
                    &mut scratch.token_ids,
                )?;
                scratch.counts.clear();
                vocab.scan_tokens(&scratch.token_ids, max_ngram_length, |idx| {
                    scratch.counts.increment(idx)
                });
                Ok(count_map_to_tfidf_entries(&scratch.counts, idf_values))
            })
            .collect();

        let rows = rows?;
        return Ok((pack_sharded_csr(rows.as_slice(), layout)?, None));
    }

    type DocEntriesAndTokens = (Vec<(u32, f32)>, Vec<u32>);
    let pairs: Result<Vec<DocEntriesAndTokens>, String> = (0..n)
        .into_par_iter()
        .map_init(WorkerScratch::new, |scratch, i| {
            let Some(text) = batch.get(i) else {
                return Ok((Vec::new(), Vec::new()));
            };
            tokenizer.encode_into_ids(
                text,
                add_special_tokens,
                &mut scratch.tok_buf,
                &mut scratch.token_ids,
            )?;
            scratch.counts.clear();
            vocab.scan_tokens(&scratch.token_ids, max_ngram_length, |idx| {
                scratch.counts.increment(idx)
            });
            let entries = count_map_to_tfidf_entries(&scratch.counts, idf_values);
            Ok((entries, scratch.token_ids.clone()))
        })
        .collect();

    let pairs = pairs?;
    let mut rows = Vec::with_capacity(n);
    let mut total_tokens = 0usize;
    for (_, toks) in &pairs {
        total_tokens += toks.len();
    }
    let mut flat_tokens = Vec::with_capacity(total_tokens);
    let mut doc_offsets = Vec::with_capacity(n + 1);
    doc_offsets.push(0i64);
    for (entries, toks) in pairs {
        rows.push(entries);
        flat_tokens.extend_from_slice(&toks);
        doc_offsets.push(flat_tokens.len() as i64);
    }
    let csr = pack_sharded_csr(rows.as_slice(), layout)?;
    Ok((csr, Some((flat_tokens, doc_offsets))))
}

/// Fused pre-tokenized `(flat_tokens, doc_offsets) -> ShardedCsrBuffers`.
pub fn flat_tokens_to_sharded_csr_full(
    flat_tokens: &[u32],
    doc_offsets: &[i64],
    vocab: &VocabTable,
    idf_values: &[f32],
    max_ngram_length: usize,
    layout: &TierLayout,
) -> Result<ShardedCsrBuffers, String> {
    let n = doc_offsets.len().saturating_sub(1);
    let rows: Vec<Vec<(u32, f32)>> = (0..n)
        .into_par_iter()
        .map_init(
            || DocCountMap::new(1024),
            |counts, i| {
                let start = doc_offsets[i] as usize;
                let end = doc_offsets[i + 1] as usize;
                counts.clear();
                vocab.scan_tokens(&flat_tokens[start..end], max_ngram_length, |idx| {
                    counts.increment(idx)
                });
                count_map_to_tfidf_entries(counts, idf_values)
            },
        )
        .collect();

    pack_sharded_csr(rows.as_slice(), layout)
}

struct SortedDocCounts {
    per_doc: Vec<Vec<(u32, u32)>>,
    indptr: Vec<i64>,
    total_nnz: usize,
}

fn flat_tokens_to_sorted_counts(
    flat_tokens: &[u32],
    doc_offsets: &[i64],
    vocab: &VocabTable,
    max_ngram_length: usize,
) -> SortedDocCounts {
    let n = doc_offsets.len().saturating_sub(1);
    let per_doc: Vec<Vec<(u32, u32)>> = (0..n)
        .into_par_iter()
        .map_init(
            || DocCountMap::new(1024),
            |counts, i| {
                let start = doc_offsets[i] as usize;
                let end = doc_offsets[i + 1] as usize;
                counts.clear();
                vocab.scan_tokens(&flat_tokens[start..end], max_ngram_length, |idx| {
                    counts.increment(idx)
                });
                let mut pairs: Vec<(u32, u32)> = counts.iter().collect();
                pairs.sort_unstable_by_key(|&(idx, _)| idx);
                pairs
            },
        )
        .collect();

    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0i64);
    let mut total_nnz = 0usize;
    for doc in &per_doc {
        total_nnz += doc.len();
        indptr.push(total_nnz as i64);
    }
    SortedDocCounts {
        per_doc,
        indptr,
        total_nnz,
    }
}

/// Produce raw unsharded BoW CSR `(indptr, indices, counts)` for `LexicalFeatureExtractor.compute_bow`.
pub fn flat_tokens_to_bow_csr(
    flat_tokens: &[u32],
    doc_offsets: &[i64],
    vocab: &VocabTable,
    max_ngram_length: usize,
) -> (Vec<i64>, Vec<i64>, Vec<u32>) {
    let SortedDocCounts {
        per_doc,
        indptr,
        total_nnz,
    } = flat_tokens_to_sorted_counts(flat_tokens, doc_offsets, vocab, max_ngram_length);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut bow_vals = Vec::with_capacity(total_nnz);
    for doc in &per_doc {
        for &(idx, c) in doc {
            indices.push(idx as i64);
            bow_vals.push(c);
        }
    }
    (indptr, indices, bow_vals)
}

/// Produce raw unsharded L2-normalized TF-IDF CSR `(indptr, indices, values)` for
/// `LexicalFeatureExtractor.transform`.
pub fn flat_tokens_to_tfidf_csr(
    flat_tokens: &[u32],
    doc_offsets: &[i64],
    vocab: &VocabTable,
    idf_values: &[f32],
    max_ngram_length: usize,
) -> (Vec<i64>, Vec<i64>, Vec<f32>) {
    let SortedDocCounts {
        per_doc,
        indptr,
        total_nnz,
    } = flat_tokens_to_sorted_counts(flat_tokens, doc_offsets, vocab, max_ngram_length);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut tfidf_vals = Vec::with_capacity(total_nnz);
    for doc in &per_doc {
        let start = tfidf_vals.len();
        let mut norm_sq = 0.0f64;
        for &(idx, c) in doc {
            indices.push(idx as i64);
            let w = (c as f32) * idf_values[idx as usize];
            norm_sq += (w as f64) * (w as f64);
            tfidf_vals.push(w);
        }
        if norm_sq > 0.0 {
            let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
            for v in &mut tfidf_vals[start..] {
                *v *= inv_norm;
            }
        }
    }
    (indptr, indices, tfidf_vals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab::{hash_ngrams_parallel, EMPTY_TOKEN_VAL};

    fn make_small_vocab() -> (VocabTable, Vec<f32>, usize) {
        let max_len = 3;
        let vocab: Vec<[u32; 3]> = vec![
            [1, EMPTY_TOKEN_VAL, EMPTY_TOKEN_VAL],
            [2, EMPTY_TOKEN_VAL, EMPTY_TOKEN_VAL],
            [3, EMPTY_TOKEN_VAL, EMPTY_TOKEN_VAL],
            [1, 2, EMPTY_TOKEN_VAL],
            [2, 3, EMPTY_TOKEN_VAL],
            [1, 2, 3],
        ];
        let flat: Vec<u32> = vocab.iter().flat_map(|r| r.iter().copied()).collect();
        let keys = hash_ngrams_parallel(&flat, vocab.len(), max_len);
        let vals: Vec<u32> = (0..vocab.len() as u32).collect();
        let table = VocabTable::from_keys_and_vals(&keys, &vals).unwrap();
        let idf = vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
        (table, idf, max_len)
    }

    #[test]
    fn test_flat_tokens_to_sharded_csr_matches_tfidf_and_shard() {
        let (table, idf, max_len) = make_small_vocab();
        let layout = TierLayout::new(&[(2, 2), (4, 2)]).unwrap();
        let flat_tokens = [1u32, 2, 3, 2, 1];
        let doc_offsets = [0i64, 3, 3, 5];

        let fused = flat_tokens_to_sharded_csr_full(
            &flat_tokens,
            &doc_offsets,
            &table,
            &idf,
            max_len,
            &layout,
        )
        .unwrap();
        let (indptr, indices, values) =
            flat_tokens_to_tfidf_csr(&flat_tokens, &doc_offsets, &table, &idf, max_len);
        let staged = crate::tiers::shard_csr_tiers(&indptr, &indices, &values, &layout).unwrap();

        assert_eq!(fused.flat_offsets, staged.flat_offsets);
        assert_eq!(fused.tier_nnz_starts, staged.tier_nnz_starts);
        assert_eq!(fused.tier_offset_starts, staged.tier_offset_starts);
    }
}
