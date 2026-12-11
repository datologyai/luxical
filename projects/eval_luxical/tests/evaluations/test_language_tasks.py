"""Tests for language identification prepare helpers."""

from __future__ import annotations

from evaluations.language_id.prepare import extract_passages, passage_is_substantial
from evaluations.programming_language_id.prepare import (
    file_extension,
    normalize_code,
    row_to_example,
)


def test_extract_passages_drops_title_and_keeps_prose() -> None:
    paragraph = "The corps was formed in 1938 and fought through the war. " * 40
    article = f"# 10th Tank Corps\n\n{paragraph}\n\n## First Formation\n\n{paragraph}"
    passages = extract_passages(article)
    assert passages
    assert all(passage_is_substantial(passage) for passage in passages)
    assert all("10th Tank Corps" not in passage for passage in passages)
    assert all(
        not line.startswith("#")
        for passage in passages
        for line in passage.splitlines()
    )


def test_extract_passages_splits_long_articles() -> None:
    sentence = "This sentence describes a historical event in some detail. "
    article = "# Title\n\n" + sentence * 400
    passages = extract_passages(article)
    assert len(passages) >= 2
    assert all(500 <= len(passage) <= 4_000 for passage in passages)


def test_extract_passages_rejects_short_and_numeric_text() -> None:
    assert extract_passages("# Stub\n\nToo short.") == []
    numeric = "1999 2000 2001 2002 " * 80
    assert extract_passages(numeric) == []


def test_normalize_code_strips_shebang_and_enforces_length() -> None:
    body = "\n".join(f"print({i})" for i in range(30))
    code = "#!/usr/bin/env python\n" + body
    normalized = normalize_code(code)
    assert normalized is not None
    assert not normalized.startswith("#!")
    assert normalized.startswith("print(0)")
    assert normalize_code("#!/bin/sh\necho hi\n") is None
    long_line = "x" * 1_001
    assert normalize_code("\n".join([long_line, *["y"] * 30])) is None


def test_c_headers_are_dropped_and_sources_kept() -> None:
    body = "\n".join(f"int value_{i} = {i};" for i in range(30))
    header = row_to_example(
        {"path": "include/foo.h", "repo_name": "acme/lib", "code": body},
        "C",
        (".c",),
    )
    source = row_to_example(
        {"path": "src/foo.c", "repo_name": "acme/lib", "code": body},
        "C",
        (".c",),
    )
    assert header is None
    assert source is not None
    assert source["target"] == "C"
    assert source["repo_name"] == "acme/lib"
    assert file_extension("src/foo.c") == ".c"
    assert file_extension("src/foo.h") == ".h"
