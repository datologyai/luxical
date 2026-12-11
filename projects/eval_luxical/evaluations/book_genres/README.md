# Book genre classification

Predict the genres of a book from its plot summary.

## What this tests

Whether an embedding of a plot summary recovers the genres catalogued for that book. A book can have several genres, and the summary is the only input. Title and author are not included.

## Source

[CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html), the plot-summary and Freebase-genre release. License: CC BY-SA 3.0.

## Task

| | |
|---|---|
| Input | Wikipedia plot summary |
| Target | List of genres |
| Type | Multilabel |
| Columns | `id`, `text`, `target` |

`Fiction` and `Novel` are dropped. A genre is kept when it appears on at least 100 books.

## Preparation

The published tar archive is downloaded. Summaries are whitespace-normalized and must be at least 200 characters. Books with no remaining genre are dropped. Duplicate summaries and duplicate ids are dropped.

## Splits

| Split | Rows |
|---|---|
| Train | 8,020 |
| Validation | 1,003 |
| Test | 1,003 |

All 10,026 remaining books are kept. The split is 80/10/10, seed 42. Each book carries a list of genres, so individual genres are left in whatever mix that split produces.

## Scoring

Micro-F1 and macro-F1, at the probability cutoff that maximizes validation micro-F1, and precision at 3. The classifier is trained on frozen embeddings.

## Caveats

The genres come from Freebase and the summaries from Wikipedia, so the label is a catalog assignment rather than a reader's judgment of the plot. Rare genres below the 100-book cutoff are absent.
