# Rust-based Python Tokenizer to Arrow

This project provides a tiny Python extension written in Rust for tokenizing text data directly into Arrow arrays. It uses the tokenizers library from Hugging Face and serializes the output directly into a pyarrow.LargeListArray without exposing any `Encoding` objects to the Python interpreter.

The primary benefit of this approach is memory efficiency. By avoiding the creation of intermediate Python lists of integers, it significantly reduces the overhead on the Python garbage collector, making it ideal for tokenizing very large datasets. This can provide a major speedup for large batch tokenization jobs, which otherwise can get bottlenecked on Python GC.

## Features

- Very simple API
- Provides a zero-copy data transfer of resulting Arrow arrays

## Setup and Installation

### Prerequisites

- Install Rust
- Install Python

### Installation Steps

`uv run maturin develop`

## Arrow-based Tokenization

Luxical bundles in the `arrow-tokenize` Rust extension package, which exposes `ArrowTokenizer`, a fast tokenizer abstraction that operates on Arrow arrays and returns Arrow arrays. This avoids Python‑level overhead during large batch tokenization. Compared to the Python API of the `tokenizers` library, `arrow-tokenize` dramatically reduces pressure on the Python garbage collector and can deliver substantial speedups in bulk tokenization.

Key Python API functions:
- `load_arrow_tokenizer_from_pretrained(tokenizer_id: str) -> ArrowTokenizer`
- `load_arrow_tokenizer_from_file(tokenizer_file: Path | str) -> ArrowTokenizer`
- `ArrowTokenizer.tokenize(texts: pa.StringArray, add_special_tokens: bool = True) -> pa.LargeListArray`

Minimal example:

```python
import pyarrow as pa
from luxical.tokenization import load_arrow_tokenizer_from_pretrained

tok = load_arrow_tokenizer_from_pretrained("google-bert/bert-base-uncased")
token_ids = tok.tokenize(
    pa.array(["hello world", "lexical embeddings are fast"], type=pa.string()),
    add_special_tokens=False,
)
```

## Release Notes

### v2.0.0 - 2026-12-14
- Update to use `tokenizers` 1.0. For consistency with tokenizers 1.0, `tokenize` now defaults `add_special_tokens` to true. Expect 10-100x performance improvements.
- Upgrade to `pyo3` 0.29 (`abi3-py311`) and `arrow` 60, shipping `cp311-abi3` wheels covering Python 3.11–3.14.

### v1.0.2 - 2025-11-24
- Clarify supported Python versions in `pyproject.toml`

### v1.0.1 - 2025-11-24
- Correct license metadata in `pyproject.toml`

### v1.0.0 - 2025-09-22
- Initial release. Intended to be the only release until we need to bump dependency versions.
