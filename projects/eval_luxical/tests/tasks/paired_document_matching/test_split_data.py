"""Tests for paired_document_matching.split_data."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

try:
    import blingfire  # noqa: F401
except OSError:
    pytest.skip(
        "blingfire not loadable (e.g. wrong architecture)", allow_module_level=True
    )

from embeval.tasks.paired_document_matching.split_data import (
    bisect_code_cleanly,
    bisect_text_cleanly,
    create_paired_document_dataset,
)


def test_bisect_text_cleanly_sentence_rich() -> None:
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    left, right = bisect_text_cleanly(text)
    assert len(left) > 0
    assert len(right) > 0
    assert left != right
    assert left + " " not in right and right + " " not in left


def test_bisect_text_cleanly_word_fallback() -> None:
    text = "one two three four five six"
    left, right = bisect_text_cleanly(text)
    assert len(left) > 0
    assert len(right) > 0
    assert "one" in left or "one" in right
    assert "six" in left or "six" in right


def test_bisect_text_cleanly_one_word_raises() -> None:
    with pytest.raises(ValueError, match="One or fewer words not splittable"):
        bisect_text_cleanly("single")


def test_bisect_text_cleanly_balances_skewed_sentences() -> None:
    short_intro = "Intro. Short."
    long_body = " ".join(f"word{i}" for i in range(120)) + "."
    left, right = bisect_text_cleanly(f"{short_intro} {long_body}")
    ratio = min(len(left), len(right)) / max(len(left), len(right))
    assert ratio >= 0.5


def test_bisect_text_cleanly_handles_devanagari_danda() -> None:
    hindi = (
        "पहला वाक्य यहाँ लिखा गया है। दूसरा वाक्य भी काफी लंबा है। "
        "तीसरा वाक्य जानकारी देता है। चौथा वाक्य निष्कर्ष बताता है।"
    )
    left, right = bisect_text_cleanly(hindi)
    ratio = min(len(left), len(right)) / max(len(left), len(right))
    assert ratio >= 0.5
    assert "।" in left and "।" in right


def test_bisect_code_cleanly() -> None:
    code = "def foo():\n    x = 1\n    return x\n\ndef bar():\n    y = 2\n    return y"
    left, right = bisect_code_cleanly(code)
    assert "def foo" in left
    assert "def bar" in right
    assert len(left) > 0 and len(right) > 0


def test_bisect_code_cleanly_one_line_raises() -> None:
    with pytest.raises(ValueError, match="fewer than 2 lines"):
        bisect_code_cleanly("single line")


def test_create_paired_document_dataset_writes_explicit_document_columns() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source_path = tmp_path / "source.parquet"
        output_path = tmp_path / "output.parquet"
        pd.DataFrame(
            {
                "id": ["doc_1", "doc_2"],
                "text": [
                    "First sentence. Second sentence.",
                    "Third sentence. Fourth sentence.",
                ],
            }
        ).to_parquet(source_path, index=False)

        create_paired_document_dataset(
            str(source_path), str(output_path), n_sampled_docs=2
        )

        df = pd.read_parquet(output_path)

    assert df.columns.tolist() == [
        "original_document_id",
        "document_id",
        "text",
    ]
    assert sorted(df["original_document_id"].unique().tolist()) == ["doc_1", "doc_2"]
    assert len(df) == 4


def test_create_paired_document_dataset_raises_on_too_small_source() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source_path = tmp_path / "source.parquet"
        output_path = tmp_path / "output.parquet"
        pd.DataFrame(
            {
                "id": ["doc_1", "doc_2"],
                "text": [
                    "First sentence. Second sentence.",
                    "Third sentence. Fourth sentence.",
                ],
            }
        ).to_parquet(source_path, index=False)

        with pytest.raises(ValueError, match="n_sampled_docs=50,000"):
            create_paired_document_dataset(str(source_path), str(output_path))
