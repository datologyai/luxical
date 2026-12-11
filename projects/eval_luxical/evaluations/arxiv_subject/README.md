# arXiv research-subject classification

Predict a paper's primary arXiv category from its abstract.

## What this tests

Whether an embedding of an abstract can tell specialized research fields apart, for example machine learning (`cs.LG`), computer vision (`cs.CV`), and computational linguistics (`cs.CL`). The abstract is the only input. Category names and submission dates are used to build the label and the split, then removed.

## Source

[arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot) (`librarian-bots/arxiv-metadata-snapshot`), revision `c428226b689a0e17db2cd55265133b9eca15d97f`. Metadata is CC0 1.0. Abstracts remain under each paper's own license.

## Task

| | |
|---|---|
| Input | Abstract |
| Target | Primary arXiv category, the first category listed on the record |
| Type | Multiclass |
| Columns | `id`, `text`, `target` |

## Preparation

Every parquet shard in the snapshot is downloaded. Abstracts are whitespace-normalized. Records need a category, a parseable first-version date, and an abstract of at least 200 characters. The label set is the 40 most common primary categories. Duplicate abstracts and duplicate ids are dropped.

## Splits

| Split | Rows |
|---|---|
| Train | 400,000 |
| Validation | 50,000 |
| Test | 50,000 |

The newest 500,000 papers in the filtered pool are kept and cut by first-version date, oldest first. The submission date is dropped after the cut.

## Scoring

Accuracy and macro-F1 on a classifier trained on frozen embeddings.

## Caveats

The 40-category cutoff drops long-tail subjects, so this is a frequent-field task. A paper's other categories are ignored. Chronological splits mean the test set is later work than the training set.
