from __future__ import annotations

import uuid
from unittest.mock import Mock

import fsspec

from luxical._native import ArrowTokenizer
from luxical.tokenization import load_arrow_tokenizer_from_file
from tests.testing_utils import create_test_arrow_tokenizer


def test_load_arrow_tokenizer_from_remote_file() -> None:
    tokenizer_state = '{"test": "tokenizer"}'
    path = f"memory://luxical/test-tokenizer-{uuid.uuid4().hex}.json"
    fs = fsspec.filesystem("memory")
    try:
        with fs.open(path, "w") as f:
            f.write(tokenizer_state)

        import luxical.tokenization

        original_tokenizer = luxical.tokenization.ArrowTokenizer
        try:
            mock_tokenizer = Mock(return_value=tokenizer_state)
            luxical.tokenization.ArrowTokenizer = mock_tokenizer
            loaded = load_arrow_tokenizer_from_file(path)
        finally:
            luxical.tokenization.ArrowTokenizer = original_tokenizer
    finally:
        fs.rm(path)

    assert loaded == tokenizer_state
    mock_tokenizer.assert_called_once_with(tokenizer_state)


def test_arrow_tokenizer_to_str_round_trips() -> None:
    serialized = create_test_arrow_tokenizer().to_str()
    assert ArrowTokenizer(serialized).to_str() == serialized
