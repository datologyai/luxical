# GoEmotions emotion classification

Predict which emotions a Reddit comment expresses.

## What this tests

Whether an embedding of a short comment carries the emotions readers marked on it. A comment can express more than one emotion, including none in particular. The text is the only input.

## Source

[GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) (`google-research-datasets/go_emotions`), the `simplified` configuration, revision `add492243ff905527e67aeb8b80c082af02207c3`. License: CC BY 4.0.

## Task

| | |
|---|---|
| Input | Reddit comment |
| Target | List of emotions from the 28 simplified labels, including `neutral` |
| Type | Multilabel |
| Columns | `id`, `text`, `target` |

## Preparation

The official train, validation, and test splits are loaded and kept. Empty comments are dropped. When a source id repeats, later copies get a numeric suffix.

## Splits

| Split | Rows |
|---|---|
| Train | 43,410 |
| Validation | 5,426 |
| Test | 5,427 |

The official splits are kept in full.

## Scoring

Micro-F1 and macro-F1, at the probability cutoff that maximizes validation micro-F1, and precision at 3. The classifier is trained on frozen embeddings.

## Caveats

The simplified labels already combine the original annotations, and readers disagree on short, sarcastic, or mixed comments. `neutral` is a real label, so a comment with no marked emotion is still a positive example of that class.
