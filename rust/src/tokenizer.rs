use arrow::pyarrow::{FromPyArrow, ToPyArrow};
use arrow_array::array::{LargeListArray, LargeStringArray};
use arrow_array::builder::{LargeListBuilder, UInt32Builder};
use arrow_array::{Array, ArrayRef, StringArray};
use arrow_data::ArrayData;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PySequence, PyString};
use rayon::prelude::*;
use tokenizers::pipeline::{EncodeOptions, Tokenizer};
use tokenizers::{canonicalize_str, from_json, to_json};

/// Owned text batch extracted from either a PyArrow `StringArray`/`LargeStringArray`
/// or a Python `Sequence[str]`, safe to process across Rayon threads with GIL released.
pub enum TextBatch {
    ArrowString(ArrayRef),
    ArrowLargeString(ArrayRef),
    FlatStrings { data: String, offsets: Vec<usize> },
}

impl TextBatch {
    pub fn from_py(texts: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Fast path: PyArrow array (supports both StringArray and LargeStringArray).
        if texts.hasattr("__arrow_c_array__")? || texts.hasattr("_export_to_c")? {
            let array_data = ArrayData::from_pyarrow_bound(texts)?;
            let array = arrow_array::make_array(array_data);
            if array.as_any().is::<StringArray>() {
                return Ok(TextBatch::ArrowString(array));
            }
            if array.as_any().is::<LargeStringArray>() {
                return Ok(TextBatch::ArrowLargeString(array));
            }
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected a pyarrow StringArray, LargeStringArray, or Sequence[str].",
            ));
        }

        // Direct Python Sequence[str] extraction into one contiguous buffer (no Arrow round-trip).
        if texts.is_instance_of::<PyString>() || texts.is_instance_of::<PyBytes>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected a pyarrow StringArray, LargeStringArray, or Sequence[str], not str/bytes.",
            ));
        }
        let seq = texts.downcast::<PySequence>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "Expected a pyarrow StringArray, LargeStringArray, or Sequence[str].",
            )
        })?;
        let n = seq.len()?;
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut data = String::with_capacity(n.saturating_mul(64));
        for i in 0..n {
            let item = seq.get_item(i)?;
            let s: pyo3::pybacked::PyBackedStr = item.extract()?;
            data.push_str(&s);
            offsets.push(data.len());
        }
        Ok(TextBatch::FlatStrings { data, offsets })
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            TextBatch::ArrowString(arr) => arr.len(),
            TextBatch::ArrowLargeString(arr) => arr.len(),
            TextBatch::FlatStrings { offsets, .. } => offsets.len() - 1,
        }
    }

    #[inline]
    pub fn get(&self, i: usize) -> Option<&str> {
        match self {
            TextBatch::ArrowString(arr) => {
                let sa = arr.as_any().downcast_ref::<StringArray>().unwrap();
                if sa.is_null(i) {
                    None
                } else {
                    Some(sa.value(i))
                }
            }
            TextBatch::ArrowLargeString(arr) => {
                let sa = arr.as_any().downcast_ref::<LargeStringArray>().unwrap();
                if sa.is_null(i) {
                    None
                } else {
                    Some(sa.value(i))
                }
            }
            TextBatch::FlatStrings { data, offsets } => {
                let start = unsafe { *offsets.get_unchecked(i) };
                let end = unsafe { *offsets.get_unchecked(i + 1) };
                Some(&data[start..end])
            }
        }
    }
}

#[pyclass(module = "luxical._native")]
pub struct ArrowTokenizer {
    pub(crate) tokenizer: Tokenizer,
}

impl ArrowTokenizer {
    pub(crate) fn encode_into_ids(
        &self,
        text: &str,
        add_special_tokens: bool,
        tok_scratch: &mut Vec<tokenizers::pipeline::Token>,
        out_ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        tok_scratch.clear();
        out_ids.clear();
        let mut encode_options = EncodeOptions::default();
        encode_options.add_special_tokens = add_special_tokens;
        self.tokenizer
            .encode_into(text, &encode_options, tok_scratch)
            .map_err(|err| format!("Failed to encode text: {err}"))?;
        out_ids.extend(tok_scratch.iter().map(|t| t.id()));
        Ok(())
    }
}

#[pymethods]
impl ArrowTokenizer {
    #[new]
    pub fn new(json_content: &str) -> PyResult<Self> {
        let load_error = |err: &dyn std::fmt::Display| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Failed to load tokenizer from json: {err}"
            ))
        };
        let canonical = canonicalize_str(json_content).map_err(|err| load_error(&err))?;
        let tokenizer = from_json(&canonical).map_err(|err| load_error(&err))?;
        Ok(ArrowTokenizer { tokenizer })
    }

    /// Write this tokenizer as canonical `tokenizer.json`.
    pub fn to_str(&self) -> PyResult<String> {
        to_json(&self.tokenizer).map_err(|err| {
            pyo3::exceptions::PyValueError::new_err(format!("Failed to serialize tokenizer: {err}"))
        })
    }

    /// Tokenizes a pyarrow StringArray / LargeStringArray (or Sequence[str]) and returns a pyarrow.LargeListArray.
    #[pyo3(signature = (texts, add_special_tokens = true))]
    pub fn tokenize(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        add_special_tokens: bool,
    ) -> PyResult<PyObject> {
        let batch = TextBatch::from_py(texts)?;
        let n = batch.len();

        let results: Result<Vec<Option<Vec<u32>>>, String> = py.allow_threads(|| {
            let mut encode_options = EncodeOptions::default();
            encode_options.add_special_tokens = add_special_tokens;
            (0..n)
                .into_par_iter()
                .map_init(
                    || Vec::with_capacity(512),
                    |scratch, i| match batch.get(i) {
                        None => Ok(None),
                        Some(text) => {
                            scratch.clear();
                            self.tokenizer
                                .encode_into(text, &encode_options, scratch)
                                .map(|()| Some(scratch.iter().map(|t| t.id()).collect()))
                                .map_err(|err| format!("Failed to encode text: {err}"))
                        }
                    },
                )
                .collect()
        });

        let results = results.map_err(pyo3::exceptions::PyValueError::new_err)?;
        let values_capacity: usize = results
            .iter()
            .filter_map(|ids| ids.as_ref())
            .map(|ids| ids.len())
            .sum();
        let values_builder = UInt32Builder::with_capacity(values_capacity);
        let mut list_builder = LargeListBuilder::with_capacity(values_builder, n);

        for ids_opt in results {
            if let Some(ids) = ids_opt {
                list_builder.values().append_slice(&ids);
                list_builder.append(true);
            } else {
                list_builder.append(false);
            }
        }

        let list_array: LargeListArray = list_builder.finish();
        list_array.to_data().to_pyarrow(py)
    }
}
