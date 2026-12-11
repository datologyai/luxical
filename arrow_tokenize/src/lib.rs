use arrow::pyarrow::{FromPyArrow, ToPyArrow};
use arrow_array::builder::{LargeListBuilder, UInt32Builder};
use arrow_array::{Array, StringArray};
use arrow_data::ArrayData;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use rayon::prelude::*;
use tokenizers::pipeline::{EncodeOptions, Tokenizer};
use tokenizers::{canonicalize_str, from_json, to_json};

#[pyclass]
struct ArrowTokenizer {
    tokenizer: Tokenizer,
}

#[pymethods]
impl ArrowTokenizer {
    #[new]
    fn new(json_content: &str) -> PyResult<Self> {
        let load_error = |err: &dyn std::fmt::Display| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Failed to load tokenizer from json: {err}"
            ))
        };
        // The v1 reader only accepts canonical tokenizer JSON.
        let canonical = canonicalize_str(json_content).map_err(|err| load_error(&err))?;
        let tokenizer = from_json(&canonical).map_err(|err| load_error(&err))?;
        Ok(ArrowTokenizer { tokenizer })
    }

    /// Write this tokenizer as canonical `tokenizer.json`.
    fn to_str(&self) -> PyResult<String> {
        to_json(&self.tokenizer).map_err(|err| {
            pyo3::exceptions::PyValueError::new_err(format!("Failed to serialize tokenizer: {err}"))
        })
    }

    /// Tokenizes a pyarrow StringArray and returns a pyarrow.LargeListArray.
    #[pyo3(signature = (texts, add_special_tokens = true))]
    fn tokenize<'py>(
        &self,
        py: Python<'py>,
        texts: &Bound<'py, PyAny>,
        add_special_tokens: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Convert pyarrow object to rust StringArray
        let array_data = ArrayData::from_pyarrow_bound(texts)?;
        let array = arrow_array::make_array(array_data);
        let string_array = array
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("Expected a StringArray"))?;

        let mut encode_options = EncodeOptions::default();
        encode_options.add_special_tokens = add_special_tokens;
        let results: PyResult<Vec<Option<Vec<u32>>>> = (0..string_array.len())
            .into_par_iter()
            .map(|i| {
                if string_array.is_null(i) {
                    return Ok(None);
                }
                let mut tokens = Vec::new();
                self.tokenizer
                    .encode_into(string_array.value(i), &encode_options, &mut tokens)
                    .map(|()| Some(tokens.into_iter().map(|token| token.id()).collect()))
                    .map_err(|err| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "Failed to encode text: {err}"
                        ))
                    })
            })
            .collect();

        let results = results?;

        let values_capacity: usize = results
            .iter()
            .filter_map(|ids| ids.as_ref())
            .map(|ids| ids.len())
            .sum();
        let values_builder = UInt32Builder::with_capacity(values_capacity);
        let mut list_builder = LargeListBuilder::with_capacity(values_builder, string_array.len());

        for ids_opt in results {
            if let Some(ids) = ids_opt {
                list_builder.values().append_slice(&ids);
                list_builder.append(true);
            } else {
                list_builder.append(false);
            }
        }

        // Build the final LargeListArray.
        let list_array = list_builder.finish();
        list_array.to_data().to_pyarrow(py)
    }
}

/// Python module implemented in Rust.
#[pymodule]
fn arrow_tokenize(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ArrowTokenizer>()?;
    // Expose the crate version as `arrow_tokenize.__version__`
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
