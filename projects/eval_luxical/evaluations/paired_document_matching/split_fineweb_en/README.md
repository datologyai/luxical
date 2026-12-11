# FineWeb English paired document matching

Find the other half of an English web page.

This is one instance of [paired document matching](../README.md). How documents are cut, how the two halves are stored, and how the error rate is computed are described there.

## Source

[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (`HuggingFaceFW/fineweb`), config `sample-10BT`, revision `9bb295ddab0e05d785b879661af7260fed5140fc` (tag `v1.4.0`). License: ODC-BY.

## This instance

| | |
|---|---|
| Task id | `split_fineweb_en` |
| Text | English web pages |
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
