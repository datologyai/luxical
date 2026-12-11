# TypeScript paired document matching

Find the other half of a TypeScript source file.

This is one instance of [paired document matching](../README.md). How documents are cut, how the two halves are stored, and how the error rate is computed are described there.

## Source

[CodeParrot GitHub Code](https://huggingface.co/datasets/codeparrot/github-code) (`codeparrot/github-code`). Config `TypeScript-all`, revision `b88aff789d4fe05af7cd4faa78cdfe855930e40c`, split `partial-train`. Files keep the licenses of their repositories.

## This instance

| | |
|---|---|
| Task id | `split_codeparrot_typescript` |
| Text | TypeScript source, with a leading shebang removed |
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
