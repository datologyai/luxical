"""Unit tests for supervised task prepare helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evaluations.amazon_products.prepare import (
    MIN_SURVIVING_ROWS,
    AmazonAuditError,
    clean_main_category,
    join_description,
    require_min_surviving_rows,
)
from evaluations.common import task_cache_dir, write_supervised_parquets
from evaluations.stackoverflow_tags.prepare import html_to_text
from evaluations.text_baselines import load_supervised_splits


def test_join_description_and_category() -> None:
    assert join_description([" Alpha ", "", None, "Beta"]) == "Alpha\nBeta"
    assert join_description(None) == ""
    assert clean_main_category("  Books ") == "Books"
    assert clean_main_category("null") is None
    assert clean_main_category(None) is None


def test_amazon_audit_refuses_small_pools() -> None:
    audit = {
        "n_rows_scanned": 100,
        "n_short_or_empty_description": 90,
        "n_missing_main_category": 8,
        "n_duplicate_asin": 0,
    }
    with pytest.raises(AmazonAuditError):
        require_min_surviving_rows(MIN_SURVIVING_ROWS - 1, audit=audit)
    require_min_surviving_rows(MIN_SURVIVING_ROWS, audit=audit)


def test_html_to_text_keeps_code_text() -> None:
    raw = "<p>See <code>a&lt;b</code><br>next</p>"
    text = html_to_text(raw)
    assert "<p>" not in text
    assert "<code>" not in text
    assert "a<b" in text
    assert "next" in text


def test_multilabel_parquet_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evaluations.common.CACHE_ROOT", tmp_path / "cache")
    cache_dir = task_cache_dir("multilabel_roundtrip")
    train = pd.DataFrame(
        {"id": ["1"], "text": ["alpha"], "target": [["python", "sql"]]}
    )
    validation = pd.DataFrame(
        {"id": ["2"], "text": ["beta"], "target": [["javascript"]]}
    )
    test = pd.DataFrame({"id": ["3"], "text": ["gamma"], "target": [["sql"]]})
    write_supervised_parquets(cache_dir, train, validation, test)
    loaded, _, _ = load_supervised_splits(cache_dir)
    assert list(loaded["target"].iloc[0]) == ["python", "sql"]
