# English Wikipedia paired document matching

Find the other half of an English Wikipedia article.

This is one instance of [paired document matching](../README.md). How documents are cut, how the two halves are stored, and how the error rate is computed are described there.

## Source

[FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki) (`HuggingFaceFW/finewiki`), config `en`, revision `8bd13e72e6a002407649b3e898535f42ceb1aeb9`. License: CC BY-SA 4.0.

## This instance

| | |
|---|---|
| Task id | `split_wikipedia_en` |
| Text | English Wikipedia articles |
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
