# Natural language identification

Identify the language of a Wikipedia passage.

## What this tests

Whether an embedding preserves which language a passage is written in. The passage is the only input. The Wikipedia edition is used to assign the label and is not included in the text. A long enough passage is often identifiable from characters alone, so this is a lexical task as much as a semantic one.

## Source

[FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki) (`HuggingFaceFW/finewiki`), revision `8bd13e72e6a002407649b3e898535f42ceb1aeb9`, the cleaned Wikipedia editions. License: CC BY-SA 4.0.

## Task

| | |
|---|---|
| Input | A prose passage from one article |
| Target | One of ten languages |
| Type | Multiclass |
| Columns | `id`, `text`, `target` |

The labels are English, Chinese, Spanish, French, Arabic, Russian, Portuguese, German, Hindi, and Japanese. There is no catch-all class.

## Preparation

Each edition is streamed until 50,000 passages are kept. Markdown headings, bare URLs, and link markup are removed. Passages are built from paragraphs, split on sentence boundaries when a paragraph is longer than 4,000 characters, and must be 500–4,000 characters with at least 300 letters and no more digits than letters. At most eight passages are taken from one article. Duplicate passages are dropped.

## Splits

| Split | Rows |
|---|---|
| Train | 400,001 |
| Validation | 50,003 |
| Test | 49,996 |

Passages that share an article stay in the same split, so a model cannot memorize one article and see another passage from it at test time. All 500,000 passages are kept. Seed 42. Articles are assigned to train, then validation, then test until those sets reach 400,000, 50,000, and 50,000 passages. The article that crosses a target is kept whole.

## Scoring

Accuracy and macro-F1 on a classifier trained on frozen embeddings. A character n-gram baseline is the right comparison, because script and character patterns carry most of the signal.

## Caveats

The label is the Wikipedia edition the article came from, which can disagree with a quotation or a mixed-language paragraph. Performance here is evidence about language identity, not about understanding what the passage says.
