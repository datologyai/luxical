mod kernels;
mod quantized;
mod sequence;
mod simd;
mod summaries;
mod tiers;
mod tokenizer;
mod vocab;

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::summaries::SpaceSavingEngine;
use crate::tiers::{validate_offsets, ShardedCsrBuffers, TierLayout};
use crate::tokenizer::{ArrowTokenizer, TextBatch};
use crate::vocab::{hash_ngrams_parallel, VocabTable};

type BowCsrPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<u32>>,
);

type TfidfCsrPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
);

type ShardedCsrPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
    Vec<usize>,
    Vec<usize>,
);

type ShardedCsrWithTokensPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
    Vec<usize>,
    Vec<usize>,
    Option<Bound<'py, PyArray1<u32>>>,
    Option<Bound<'py, PyArray1<i64>>>,
);

/// Convert `ShardedCsrBuffers` into a Python tuple:
/// `(flat_indices, flat_values, flat_offsets, tier_nnz_starts, tier_offset_starts)`.
fn sharded_buffers_to_py<'py>(py: Python<'py>, buf: ShardedCsrBuffers) -> ShardedCsrPy<'py> {
    (
        PyArray1::from_vec(py, buf.flat_indices),
        PyArray1::from_vec(py, buf.flat_values),
        PyArray1::from_vec(py, buf.flat_offsets),
        buf.tier_nnz_starts,
        buf.tier_offset_starts,
    )
}

#[pyclass(module = "luxical._native")]
pub struct NativeFeaturizer {
    vocab: VocabTable,
    idf_values: Vec<f32>,
    max_ngram_length: usize,
    vocab_size: usize,
}

impl NativeFeaturizer {
    fn validate_layout(&self, tier_specs: &[(usize, usize)]) -> PyResult<TierLayout> {
        let layout =
            TierLayout::new(tier_specs).map_err(pyo3::exceptions::PyValueError::new_err)?;
        if layout.total_vocab != self.vocab_size {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "tier_specs vocab sum ({}) != featurizer vocab_size ({}).",
                layout.total_vocab, self.vocab_size
            )));
        }
        Ok(layout)
    }
}

#[pymethods]
impl NativeFeaturizer {
    #[new]
    pub fn new(
        ngram_keys: PyReadonlyArray1<'_, i64>,
        ngram_values: PyReadonlyArray1<'_, u32>,
        idf_values: PyReadonlyArray1<'_, f32>,
        max_ngram_length: usize,
    ) -> PyResult<Self> {
        let keys = ngram_keys.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("ngram_keys must be C-contiguous int64.")
        })?;
        let vals = ngram_values.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("ngram_values must be C-contiguous uint32.")
        })?;
        let idfs = idf_values.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("idf_values must be C-contiguous float32.")
        })?;
        let vocab_size = idfs.len();
        if vocab_size >= u32::MAX as usize {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "vocab_size must be < 2^32 - 1.",
            ));
        }
        for &v in vals {
            if (v as usize) >= vocab_size {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "ngram_values entry {v} out of range for vocab_size {vocab_size}."
                )));
            }
        }
        let vocab = VocabTable::from_keys_and_vals(keys, vals)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            vocab,
            idf_values: idfs.to_vec(),
            max_ngram_length,
            vocab_size,
        })
    }

    #[getter]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[getter]
    pub fn max_ngram_length(&self) -> usize {
        self.max_ngram_length
    }

    /// Compute BoW CSR `(indptr, indices, counts)` from flat `(tokens, doc_offsets)`.
    pub fn bow_from_flat_tokens<'py>(
        &self,
        py: Python<'py>,
        flat_tokens: PyReadonlyArray1<'_, u32>,
        doc_offsets: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<BowCsrPy<'py>> {
        let tokens = flat_tokens.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("flat_tokens must be contiguous uint32.")
        })?;
        let offsets = doc_offsets.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("doc_offsets must be contiguous int64.")
        })?;
        validate_offsets(offsets, tokens.len(), "doc_offsets")
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let (indptr, indices, bow_vals) = py.allow_threads(|| {
            kernels::flat_tokens_to_bow_csr(tokens, offsets, &self.vocab, self.max_ngram_length)
        });
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
            PyArray1::from_vec(py, bow_vals),
        ))
    }

    /// Compute L2-normalized TF-IDF CSR `(indptr, indices, values)` from flat `(tokens, doc_offsets)`.
    pub fn tfidf_from_flat_tokens<'py>(
        &self,
        py: Python<'py>,
        flat_tokens: PyReadonlyArray1<'_, u32>,
        doc_offsets: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<TfidfCsrPy<'py>> {
        let tokens = flat_tokens.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("flat_tokens must be contiguous uint32.")
        })?;
        let offsets = doc_offsets.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("doc_offsets must be contiguous int64.")
        })?;
        validate_offsets(offsets, tokens.len(), "doc_offsets")
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let (indptr, indices, tfidf_vals) = py.allow_threads(|| {
            kernels::flat_tokens_to_tfidf_csr(
                tokens,
                offsets,
                &self.vocab,
                &self.idf_values,
                self.max_ngram_length,
            )
        });
        Ok((
            PyArray1::from_vec(py, indptr),
            PyArray1::from_vec(py, indices),
            PyArray1::from_vec(py, tfidf_vals),
        ))
    }

    /// Fused `texts -> ShardedCsrBuffers` across `T >= 1` tiers, optionally returning
    /// the flattened `(flat_tokens, doc_offsets)` from tokenization.
    #[pyo3(signature = (tokenizer, texts, tier_specs, add_special_tokens = false, return_tokens = false))]
    pub fn texts_to_sharded_csr<'py>(
        &self,
        py: Python<'py>,
        tokenizer: &ArrowTokenizer,
        texts: &Bound<'_, PyAny>,
        tier_specs: Vec<(usize, usize)>,
        add_special_tokens: bool,
        return_tokens: bool,
    ) -> PyResult<ShardedCsrWithTokensPy<'py>> {
        let layout = self.validate_layout(&tier_specs)?;
        let batch = TextBatch::from_py(texts)?;
        let (buf, maybe_tokens) = py
            .allow_threads(|| {
                kernels::texts_to_sharded_csr_full(
                    &batch,
                    tokenizer,
                    &self.vocab,
                    &self.idf_values,
                    self.max_ngram_length,
                    &layout,
                    add_special_tokens,
                    return_tokens,
                )
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let (offsets, values, indices, tier_nnz, tier_bags) = sharded_buffers_to_py(py, buf);
        let (flat_tok_py, doc_off_py) = match maybe_tokens {
            Some((ft, doff)) => (
                Some(PyArray1::from_vec(py, ft)),
                Some(PyArray1::from_vec(py, doff)),
            ),
            None => (None, None),
        };
        Ok((
            offsets,
            values,
            indices,
            tier_nnz,
            tier_bags,
            flat_tok_py,
            doc_off_py,
        ))
    }

    /// Fused pre-tokenized `(flat_tokens, doc_offsets) -> ShardedCsrBuffers`.
    pub fn flat_tokens_to_sharded_csr<'py>(
        &self,
        py: Python<'py>,
        flat_tokens: PyReadonlyArray1<'_, u32>,
        doc_offsets: PyReadonlyArray1<'_, i64>,
        tier_specs: Vec<(usize, usize)>,
    ) -> PyResult<ShardedCsrPy<'py>> {
        let layout = self.validate_layout(&tier_specs)?;
        let tokens = flat_tokens.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("flat_tokens must be contiguous uint32.")
        })?;
        let offsets = doc_offsets.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("doc_offsets must be contiguous int64.")
        })?;
        validate_offsets(offsets, tokens.len(), "doc_offsets")
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let buf = py
            .allow_threads(|| {
                kernels::flat_tokens_to_sharded_csr_full(
                    tokens,
                    offsets,
                    &self.vocab,
                    &self.idf_values,
                    self.max_ngram_length,
                    &layout,
                )
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(sharded_buffers_to_py(py, buf))
    }
}

/// Hash a 2D `uint32` array of shape `(num_ngrams, max_ngram_length)` into `int64` FNV-1a hashes.
#[pyfunction]
fn hash_ngrams<'py>(
    py: Python<'py>,
    ngrams: PyReadonlyArray2<'_, u32>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let shape = ngrams.shape();
    let num_rows = shape[0];
    let width = shape[1];
    let flat = ngrams.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("ngrams must be a C-contiguous 2D uint32 array.")
    })?;
    let hashes = py.allow_threads(|| hash_ngrams_parallel(flat, num_rows, width));
    Ok(PyArray1::from_vec(py, hashes))
}

/// Partition a `B`-row CSR matrix across `T >= 1` frequency tiers and per-tier modulo shards.
#[pyfunction]
fn shard_csr_tiers<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'_, i64>,
    indices: PyReadonlyArray1<'_, i64>,
    values: PyReadonlyArray1<'_, f32>,
    tier_specs: Vec<(usize, usize)>,
) -> PyResult<ShardedCsrPy<'py>> {
    let layout = TierLayout::new(&tier_specs).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let indptr_s = indptr
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("indptr must be contiguous int64."))?;
    let indices_s = indices.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("indices must be contiguous int64.")
    })?;
    let values_s = values.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("values must be contiguous float32.")
    })?;
    let buf = py
        .allow_threads(|| tiers::shard_csr_tiers(indptr_s, indices_s, values_s, &layout))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(sharded_buffers_to_py(py, buf))
}

type SpaceSavingFinishPy<'py> = (
    Bound<'py, PyArray2<u32>>,
    Bound<'py, PyArray1<i64>>,
    u64,
    u64,
);

type MergedSummaryPy<'py> = (Bound<'py, PyArray2<u32>>, Bound<'py, PyArray1<i64>>, u64);

#[pyclass(module = "luxical._native")]
pub struct SpaceSavingAccumulator {
    engine: SpaceSavingEngine,
}

#[pymethods]
impl SpaceSavingAccumulator {
    #[new]
    #[pyo3(signature = (max_ngram_length, num_top_items, num_shards=1, max_ngrams_per_document=None, random_seed=0))]
    pub fn new(
        max_ngram_length: usize,
        num_top_items: usize,
        num_shards: usize,
        max_ngrams_per_document: Option<usize>,
        random_seed: u64,
    ) -> PyResult<Self> {
        let engine = SpaceSavingEngine::new(
            max_ngram_length,
            num_top_items,
            num_shards,
            max_ngrams_per_document,
            random_seed,
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self { engine })
    }

    pub fn update_batch(
        &mut self,
        py: Python<'_>,
        flat_tokens: PyReadonlyArray1<'_, u32>,
        doc_offsets: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<()> {
        let tokens = flat_tokens.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("flat_tokens must be contiguous uint32.")
        })?;
        let offsets = doc_offsets.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("doc_offsets must be contiguous int64.")
        })?;
        validate_offsets(offsets, tokens.len(), "doc_offsets")
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        py.allow_threads(|| self.engine.update_batch(tokens, offsets))
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Tokenize a batch of texts in Rust and update the Space-Saving summary directly,
    /// without allocating an intermediate PyArrow token list array.
    #[pyo3(signature = (tokenizer, texts, add_special_tokens = false))]
    pub fn update_texts(
        &mut self,
        py: Python<'_>,
        tokenizer: &ArrowTokenizer,
        texts: &Bound<'_, PyAny>,
        add_special_tokens: bool,
    ) -> PyResult<usize> {
        use rayon::prelude::*;
        let batch = TextBatch::from_py(texts)?;
        let n = batch.len();
        if n == 0 {
            return Ok(0);
        }
        py.allow_threads(|| -> Result<(), String> {
            let tokenized: Result<Vec<Vec<u32>>, String> = (0..n)
                .into_par_iter()
                .map_init(
                    || Vec::with_capacity(512),
                    |tok_scratch, i| {
                        let mut ids = Vec::new();
                        if let Some(text) = batch.get(i) {
                            tokenizer.encode_into_ids(
                                text,
                                add_special_tokens,
                                tok_scratch,
                                &mut ids,
                            )?;
                        }
                        Ok(ids)
                    },
                )
                .collect();
            let tokenized = tokenized?;
            let total_tokens: usize = tokenized.iter().map(|v| v.len()).sum();
            let mut flat_tokens = Vec::with_capacity(total_tokens);
            let mut doc_offsets = Vec::with_capacity(n + 1);
            doc_offsets.push(0i64);
            for ids in tokenized {
                flat_tokens.extend_from_slice(&ids);
                doc_offsets.push(flat_tokens.len() as i64);
            }
            self.engine.update_batch(&flat_tokens, &doc_offsets)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(n)
    }

    pub fn finish<'py>(&self, py: Python<'py>) -> PyResult<SpaceSavingFinishPy<'py>> {
        let width = self.engine.max_ngram_length();
        let (flat_ngs, counts, total_seen, collisions) = py.allow_threads(|| self.engine.finish());
        let num_items = counts.len();
        let ngs_2d = PyArray1::from_vec(py, flat_ngs)
            .reshape([num_items, width])
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok((
            ngs_2d,
            PyArray1::from_vec(py, counts),
            total_seen,
            collisions,
        ))
    }
}

/// Merge multiple `(ngrams_2d_u32, counts_1d_i64)` summaries into the top `num_top_items`
/// n-grams sorted in ascending count order.
#[pyfunction]
fn merge_ngram_summaries<'py>(
    py: Python<'py>,
    ngrams_list: Vec<PyReadonlyArray2<'_, u32>>,
    counts_list: Vec<PyReadonlyArray1<'_, i64>>,
    num_top_items: usize,
) -> PyResult<MergedSummaryPy<'py>> {
    if ngrams_list.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ngrams_list must be non-empty.",
        ));
    }
    if ngrams_list.len() != counts_list.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ngrams_list and counts_list must have the same length.",
        ));
    }
    let width = ngrams_list[0].shape()[1];
    let mut slices: Vec<(&[u32], &[i64])> = Vec::with_capacity(ngrams_list.len());
    for (ngs, counts) in ngrams_list.iter().zip(counts_list.iter()) {
        let shape = ngs.shape();
        if shape[1] != width {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "All ngrams arrays must have the same width ({width}), got {}.",
                shape[1]
            )));
        }
        let ngs_s = ngs.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("ngrams must be C-contiguous 2D uint32.")
        })?;
        let counts_s = counts.as_slice().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("counts must be contiguous 1D int64.")
        })?;
        if shape[0] != counts_s.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "ngrams row count ({}) != counts length ({}).",
                shape[0],
                counts_s.len()
            )));
        }
        slices.push((ngs_s, counts_s));
    }

    let (flat_ngs, out_counts, collisions) =
        py.allow_threads(|| summaries::merge_ngram_summaries(&slices, width, num_top_items));
    let num_items = out_counts.len();
    let ngs_2d = PyArray1::from_vec(py, flat_ngs)
        .reshape([num_items, width])
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((ngs_2d, PyArray1::from_vec(py, out_counts), collisions))
}

/// Fused parallel 8-bit uniform scalar quantization of a 2D `float32` matrix in `[-limit, limit]`.
///
/// Allocates only the `uint8` output buffer (`1 byte/elem`) and matches `np.rint` round-half-to-even.
#[pyfunction]
fn uniform_scalar_quantize_u8<'py>(
    py: Python<'py>,
    emb_matrix: PyReadonlyArray2<'_, f32>,
    limit: f64,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    use rayon::prelude::*;

    if !(limit > 0.0 && limit.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "limit must be finite and > 0.",
        ));
    }
    let shape = emb_matrix.shape();
    let (rows, cols) = (shape[0], shape[1]);
    let src = emb_matrix.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("emb_matrix must be C-contiguous 2D float32.")
    })?;

    let out = py.allow_threads(|| {
        const CHUNK: usize = 16_384;
        let max_val = 2.0 * limit;
        let bin_width = max_val / 255.0;
        let mut out = vec![0u8; src.len()];
        let quantize_chunk = |dst_chunk: &mut [u8], src_chunk: &[f32]| {
            for (d, &v) in dst_chunk.iter_mut().zip(src_chunk.iter()) {
                let clipped = (v as f64 + limit).clamp(0.0, max_val);
                *d = (clipped / bin_width).round_ties_even() as u8;
            }
        };
        if src.len() >= CHUNK * 2 {
            out.par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK))
                .for_each(|(dst_chunk, src_chunk)| quantize_chunk(dst_chunk, src_chunk));
        } else {
            quantize_chunk(&mut out, src);
        }
        out
    });

    PyArray1::from_vec(py, out)
        .reshape([rows, cols])
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Gather selected document rows from one sharded tier's `(offsets, indices, values)`.
#[pyfunction]
fn gather_sharded_rows<'py>(
    py: Python<'py>,
    offsets: PyReadonlyArray1<'_, i64>,
    indices: PyReadonlyArray1<'_, i64>,
    values: PyReadonlyArray1<'_, f32>,
    row_indices: PyReadonlyArray1<'_, i64>,
    num_shards: usize,
) -> PyResult<TfidfCsrPy<'py>> {
    let offsets_s = offsets.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("offsets must be contiguous int64.")
    })?;
    let indices_s = indices.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("indices must be contiguous int64.")
    })?;
    let values_s = values.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("values must be contiguous float32.")
    })?;
    let rows_s = row_indices.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("row_indices must be contiguous int64.")
    })?;
    let (out_off, out_idx, out_val) = py
        .allow_threads(|| {
            tiers::gather_sharded_rows(offsets_s, indices_s, values_s, rows_s, num_shards)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((
        PyArray1::from_vec(py, out_off),
        PyArray1::from_vec(py, out_idx),
        PyArray1::from_vec(py, out_val),
    ))
}

/// Asymmetric per-row `uint8` weighted `EmbeddingBag` (`mode="sum"`, `include_last_offset=True`).
#[pyfunction]
fn embedding_bag_u8_cpu<'py>(
    py: Python<'py>,
    qweight: PyReadonlyArray2<'_, u8>,
    scales: PyReadonlyArray1<'_, f32>,
    biases: PyReadonlyArray1<'_, f32>,
    indices: PyReadonlyArray1<'_, i64>,
    offsets: PyReadonlyArray1<'_, i64>,
    weights: PyReadonlyArray1<'_, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = qweight.shape();
    let num_rows = shape[0];
    let dim = shape[1];
    let qweight_s = qweight.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("qweight must be a C-contiguous 2D uint8 array.")
    })?;
    let scales_s = scales.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("scales must be a contiguous 1D float32 array.")
    })?;
    let biases_s = biases.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("biases must be a contiguous 1D float32 array.")
    })?;
    let indices_s = indices.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("indices must be a contiguous 1D int64 array.")
    })?;
    let offsets_s = offsets.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("offsets must be a contiguous 1D int64 array.")
    })?;
    let weights_s = weights.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("weights must be a contiguous 1D float32 array.")
    })?;
    let num_bags = offsets_s.len().saturating_sub(1);
    let out = py
        .allow_threads(|| {
            quantized::embedding_bag_u8_cpu(
                qweight_s, num_rows, dim, scales_s, biases_s, indices_s, offsets_s, weights_s,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    PyArray1::from_vec(py, out)
        .reshape([num_bags, dim])
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Streaming CPU kernel for the bidirectional sequence encoder with document-query pooling.
#[pyfunction]
#[pyo3(signature = (
    featurizer,
    flat_tokens,
    doc_offsets,
    unigram_vidx,
    qtable,
    scales,
    biases,
    proj_bias,
    oov_row,
    state_dim,
    max_ngram_length = 0,
    max_tokens = None,
    num_threads = 0,
    total_vocab = None,
))]
#[allow(clippy::too_many_arguments)]
fn sequence_encoder_cpu<'py>(
    py: Python<'py>,
    featurizer: Option<PyRef<'_, NativeFeaturizer>>,
    flat_tokens: PyReadonlyArray1<'_, u32>,
    doc_offsets: PyReadonlyArray1<'_, i64>,
    unigram_vidx: PyReadonlyArray1<'_, i32>,
    qtable: PyReadonlyArray2<'_, u8>,
    scales: PyReadonlyArray1<'_, f32>,
    biases: PyReadonlyArray1<'_, f32>,
    proj_bias: PyReadonlyArray1<'_, f32>,
    oov_row: PyReadonlyArray1<'_, f32>,
    state_dim: usize,
    max_ngram_length: usize,
    max_tokens: Option<usize>,
    num_threads: usize,
    total_vocab: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let ft_s = flat_tokens.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("flat_tokens must be contiguous uint32.")
    })?;
    let do_s = doc_offsets.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("doc_offsets must be contiguous int64.")
    })?;
    validate_offsets(do_s, ft_s.len(), "doc_offsets")
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let uv_s = unigram_vidx.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("unigram_vidx must be contiguous int32.")
    })?;
    let qt_s = qtable.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("qtable must be a C-contiguous 2D uint8 array.")
    })?;
    let sc_s = scales.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("scales must be contiguous float32.")
    })?;
    let bi_s = biases.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("biases must be contiguous float32.")
    })?;
    let pb_s = proj_bias.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("proj_bias must be contiguous float32.")
    })?;
    let oov_s = oov_row.as_slice().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err("oov_row must be contiguous float32.")
    })?;

    let expected_cols = 5usize
        .checked_mul(state_dim)
        .and_then(|v| v.checked_add(2))
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("state_dim overflow."))?;
    if qtable.shape()[1] != expected_cols {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "qtable second dimension ({}) must equal 5*state_dim + 2 ({expected_cols}).",
            qtable.shape()[1]
        )));
    }
    let num_docs = do_s.len().saturating_sub(1);
    let (vocab_ref, max_ng, resolved_total_vocab) = match featurizer.as_ref() {
        Some(f) => (
            Some(&f.vocab),
            f.max_ngram_length,
            total_vocab.unwrap_or(f.vocab_size),
        ),
        None => (None, 1, total_vocab.unwrap_or(qtable.shape()[0])),
    };
    let out = py
        .allow_threads(|| {
            sequence::sequence_encoder_ragged(
                vocab_ref,
                max_ng,
                resolved_total_vocab,
                ft_s,
                do_s,
                uv_s,
                qt_s,
                sc_s,
                bi_s,
                pb_s,
                oov_s,
                state_dim,
                max_ngram_length,
                max_tokens,
                num_threads,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    PyArray1::from_vec(py, out)
        .reshape([num_docs, 2 * state_dim])
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ArrowTokenizer>()?;
    m.add_class::<NativeFeaturizer>()?;
    m.add_class::<SpaceSavingAccumulator>()?;
    m.add_function(wrap_pyfunction!(hash_ngrams, m)?)?;
    m.add_function(wrap_pyfunction!(shard_csr_tiers, m)?)?;
    m.add_function(wrap_pyfunction!(gather_sharded_rows, m)?)?;
    m.add_function(wrap_pyfunction!(merge_ngram_summaries, m)?)?;
    m.add_function(wrap_pyfunction!(uniform_scalar_quantize_u8, m)?)?;
    m.add_function(wrap_pyfunction!(embedding_bag_u8_cpu, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_encoder_cpu, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
