# Paired document matching

Given one half of a document, match it to the other half.

## What this tests

Whether embeddings place the two halves of one document nearer each other than either half is to the rest of the collection. The halves are written before embedding, so the model never sees the join and cannot use a shared document id. Each instance is one source: a language, a web crawl, papers, or a programming language. The folders under this one are the instances.

## Sources

English prose comes from FineWeb, FinePDFs, FineWiki, and peS2o. Other languages come from FineWeb-2. Code comes from CodeParrot GitHub Code. Each instance README names its source, config, and license.

## Task

| | |
|---|---|
| Query | One half of a document |
| Relevant document | The other half of the same document |
| Columns | `original_document_id`, `document_id`, `text` |

`document_id` is `{original_document_id}_first_half` or `{original_document_id}_second_half`. Both halves are queries, and both are candidates.

## Preparation

Each instance streams its source until 25,000 documents are accepted. A document is kept when its id is new, its length is in range, and it can be cut into two non-empty halves. The scan stops as a failure if 20 times the target have been read and the quota is still short.

Prose is kept between 500 and 50,000 characters. It is cut on sentence boundaries when the text has more than one sentence, and on word boundaries when it has one. Code is kept between 20 and 400 lines, a leading shebang is removed, and the cut is the line nearest the middle. C keeps `.c` files. Go and Rust are read from the mixed export and kept when the path ends in `.go` or `.rs`.

## Splits

| Split | Rows |
|---|---|
| Train | none |
| Validation | none |
| Test | none |
| Corpus | 50,000 |

There is no train, validation, or test split. The prepared file is the matching corpus: 50,000 rows, two per document.

## Scoring

For every half, the other half is searched for among the nearest embeddings, excluding the query itself. The reported score is the error rate at 1, 10, 100, 1,000, and 10,000 neighbors: the fraction of queries whose partner is missing from that many results.

## Caveats

A lexical baseline does well when a name, a URL, or a function is copied into both halves. Prose cuts follow the sentence splitter's idea of a sentence, which is less reliable for languages it was not built for. The 25,000 documents are the first ones in the source stream that pass the filters.
