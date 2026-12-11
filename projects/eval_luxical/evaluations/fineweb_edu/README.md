# FineWeb-Edu educational-content classification

Decide whether a web page is educational from its text.

## What this tests

Whether an embedding of a web page separates pages annotated as educational from the rest of the crawl. The page text is the only input. The numeric education score used to build the label is not shown to the model.

## Source

[FineWeb-Edu Llama 3 annotations](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations) (`HuggingFaceFW/fineweb-edu-llama3-annotations`), revision `72df4c92fb1b48beceb16016e8f695ec40a6c3a5`. License: ODC-BY.

## Task

| | |
|---|---|
| Input | Web page text |
| Target | `1` when the annotated education score is 3 or higher, otherwise `0` |
| Type | Binary classification |
| Columns | `id`, `text`, `target` |

## Preparation

The annotation split is loaded in full. Each row keeps its text. The integer education score is used only to assign the binary label and to balance the splits.

## Splits

| Split | Rows |
|---|---|
| Train | 373,939 |
| Validation | 46,742 |
| Test | 46,743 |

All 467,424 annotated pages are kept. The split is stratified 80/10/10, seed 42. Stratification uses the original integer score, so each split keeps a similar mix of score values. The score column is then dropped.

## Scoring

Gini on a classifier trained on frozen embeddings.

## Caveats

The label is a threshold on an automatic education score, so the task measures agreement with that annotator. Pages near the threshold of 3 are the hard cases, and the score itself never appears in `text`.
