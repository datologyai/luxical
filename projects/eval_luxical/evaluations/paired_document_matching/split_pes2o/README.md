# peS2o paired document matching

Find the other half of an academic paper.

This is one instance of [paired document matching](../README.md). How documents are cut, how the two halves are stored, and how the error rate is computed are described there.

## Source

[peS2o](https://huggingface.co/datasets/allenai/peS2o) (`allenai/peS2o`), config `v2`, revision `636a503e44a3ca1b58e01fb61eab0825cd574de0`. License: ODC-BY.

## This instance

| | |
|---|---|
| Task id | `split_pes2o` |
| Text | Academic paper text |
| Cut | Prose, on sentence boundaries |
| Size | 25,000 documents, two rows each |

## Splits

| Split | Rows |
|---|---|
| Train | none |
| Validation | none |
| Test | none |
| Corpus | 50,000 |

There is no train, validation, or test split. The prepared corpus is 50,000 rows: 25,000 documents, two halves each.
