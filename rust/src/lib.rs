mod kernels;
mod tiers;
mod tokenizer;
mod vocab;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyModule;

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

    /// Fused `texts -> ShardedCsrBuffers` across `T >= 1` tiers.
    #[pyo3(signature = (tokenizer, texts, tier_specs, add_special_tokens = false))]
    pub fn texts_to_sharded_csr<'py>(
        &self,
        py: Python<'py>,
        tokenizer: &ArrowTokenizer,
        texts: &Bound<'_, PyAny>,
        tier_specs: Vec<(usize, usize)>,
        add_special_tokens: bool,
    ) -> PyResult<ShardedCsrPy<'py>> {
        let layout = self.validate_layout(&tier_specs)?;
        let batch = TextBatch::from_py(texts)?;
        let buf = py
            .allow_threads(|| {
                kernels::texts_to_sharded_csr_full(
                    &batch,
                    tokenizer,
                    &self.vocab,
                    &self.idf_values,
                    self.max_ngram_length,
                    &layout,
                    add_special_tokens,
                )
            })
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(sharded_buffers_to_py(py, buf))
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

#[pymodule]
fn _native(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ArrowTokenizer>()?;
    m.add_class::<NativeFeaturizer>()?;
    m.add_function(wrap_pyfunction!(hash_ngrams, m)?)?;
    m.add_function(wrap_pyfunction!(shard_csr_tiers, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
