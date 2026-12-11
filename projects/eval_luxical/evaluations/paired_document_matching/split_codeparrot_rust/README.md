# Rust paired document matching

Find the other half of a Rust source file.

This is one instance of [paired document matching](../README.md). How documents are cut, how the two halves are stored, and how the error rate is computed are described there.

## Source

[CodeParrot GitHub Code](https://huggingface.co/datasets/codeparrot/github-code) (`codeparrot/github-code`). Config `Rust-all`, from the original mixed export at commit `b5661e6b17396364b2bcf8e68977b0d28e1ebd19`. Files keep the licenses of their repositories.

This language is absent from the converted parquet revision, so files are read from the mixed export and kept when the path ends in `.rs`.

## This instance

| | |
|---|---|
| Task id | `split_codeparrot_rust` |
| Text | Rust source, with a leading shebang removed |
| Cut | Lines, at the line nearest the middle |
| Size | 25,000 files, two rows each |

## Splits

| Split | Rows |
|---|---|
| Train | none |
| Validation | none |
| Test | none |
| Corpus | 50,000 |

There is no train, validation, or test split. The prepared corpus is 50,000 rows: 25,000 documents, two halves each.
