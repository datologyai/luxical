# C paired document matching

Find the other half of a C source file.

This is one instance of [paired document matching](../README.md). How documents are cut, how the two halves are stored, and how the error rate is computed are described there.

## Source

[CodeParrot GitHub Code](https://huggingface.co/datasets/codeparrot/github-code) (`codeparrot/github-code`). Config `C-all`, revision `b88aff789d4fe05af7cd4faa78cdfe855930e40c`, split `partial-train`. Files keep the licenses of their repositories.

Paths ending in `.c` are kept. Headers are dropped.

## This instance

| | |
|---|---|
| Task id | `split_codeparrot_c` |
| Text | C source, with a leading shebang removed |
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
