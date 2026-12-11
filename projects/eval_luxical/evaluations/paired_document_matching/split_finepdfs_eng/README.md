# FinePDFs English paired document matching

Find the other half of an English PDF.

This is one instance of [paired document matching](../README.md). How documents are cut, how the two halves are stored, and how the error rate is computed are described there.

## Source

[FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) (`HuggingFaceFW/finepdfs`), config `eng_Latn`, revision `220bac3acbf07789502c621d2d33952f51ac7f86`. A page is kept when `full_doc_lid` is `eng_Latn`. License: ODC-BY.

## This instance

| | |
|---|---|
| Task id | `split_finepdfs_eng` |
| Text | English PDF text |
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
