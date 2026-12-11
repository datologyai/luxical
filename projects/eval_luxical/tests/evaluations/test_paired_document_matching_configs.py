"""Unit tests for paired document matching instance configs."""

from __future__ import annotations

from evaluations.paired_document_matching.configs import (
    CODEPARROT_LANGS,
    codeparrot_config,
)


def test_codeparrot_task_ids() -> None:
    task_ids = [
        codeparrot_config(display, hf).task_id for display, hf in CODEPARROT_LANGS
    ]
    assert task_ids == [
        "split_codeparrot_python",
        "split_codeparrot_javascript",
        "split_codeparrot_typescript",
        "split_codeparrot_java",
        "split_codeparrot_cpp",
        "split_codeparrot_csharp",
        "split_codeparrot_c",
        "split_codeparrot_go",
        "split_codeparrot_rust",
        "split_codeparrot_php",
    ]


def test_codeparrot_c_keeps_c_files_only() -> None:
    mapper = codeparrot_config("C", "C-all").map_row
    assert mapper is not None
    kept = mapper({"code": "int x;\n", "path": "src/a.c", "repo_name": "org/repo"})
    assert kept is not None
    assert kept["id"] == "org/repo/src/a.c"
    assert (
        mapper({"code": "int x;\n", "path": "src/a.h", "repo_name": "org/repo"}) is None
    )
    assert (
        mapper({"code": "int x;\n", "path": "src/a.cpp", "repo_name": "org/repo"})
        is None
    )


def test_codeparrot_go_and_rust_filter_extensions() -> None:
    go_mapper = codeparrot_config("Go", "GO-all").map_row
    rust_mapper = codeparrot_config("Rust", "Rust-all").map_row
    assert go_mapper is not None and rust_mapper is not None
    assert (
        go_mapper({"content": "package p\n", "path": "main.go", "repo_name": "r"})
        is not None
    )
    assert (
        go_mapper({"content": "fn main() {}\n", "path": "main.rs", "repo_name": "r"})
        is None
    )
    assert (
        rust_mapper({"content": "fn main() {}\n", "path": "main.rs", "repo_name": "r"})
        is not None
    )
    assert (
        rust_mapper({"content": "package p\n", "path": "main.go", "repo_name": "r"})
        is None
    )
