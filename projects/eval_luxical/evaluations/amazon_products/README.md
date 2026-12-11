# Amazon product categorization

Predict a product's catalog category from its description.

## What this tests

Whether an embedding of a freeform description recovers a standardized category. Titles, attributes, and the category field itself are excluded from the text. Many listings have thin descriptions, so the preparation keeps only descriptions long enough to say what the product is.

## Source

[Amazon 2023 item metadata](https://huggingface.co/datasets/yufan/amazon2023-item-metadata) (`yufan/amazon2023-item-metadata`), revision `68ab448ab96430afbeef4d1bda0e6952aa47e41d`. Five category files: Books, Beauty and Personal Care, Video Games, Musical Instruments, and Industrial and Scientific. License: Amazon Reviews 2023 terms.

## Task

| | |
|---|---|
| Input | Description paragraphs, joined into one string |
| Target | `main_category`, as published |
| Type | Multiclass |
| Columns | `id`, `text`, `target` |

## Preparation

Each selected JSONL file is read in full. A row is kept when it has a parent ASIN, a `main_category`, and a description of at least 50 characters. Duplicate ASINs are dropped. That leaves 501,153 products. Six categories have fewer than 20 products, 31 rows in total, and those rows are dropped so the remaining 27 categories can be stratified. 501,122 products remain.

## Splits

| Split | Rows |
|---|---|
| Train | 400,000 |
| Validation | 50,000 |
| Test | 50,000 |

The filtered pool is above 500,000, so 500,000 products are sampled with the category mix preserved, seed 42.

## Scoring

Accuracy and macro-F1 on a classifier trained on frozen embeddings.

## Caveats

`main_category` is the source's own label, including broad buckets such as "Books" and narrow ones such as "Buy a Kindle". Descriptions are often short even after the 50-character cutoff, and the five source files do not cover the whole Amazon catalog.
