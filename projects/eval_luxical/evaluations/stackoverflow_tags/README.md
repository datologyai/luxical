# Stack Overflow tag prediction

Predict the tags of a Stack Overflow question from its body.

## What this tests

Whether an embedding of a question body recovers the tags the author and the community applied. A question can have several tags. The title is not included. Code, error messages, and prose all stay in the body.

## Source

[StackSample](https://www.kaggle.com/datasets/stackoverflow/stacksample), the Kaggle release of Stack Overflow questions and tags. License: CC BY-SA 3.0.

Place `Questions.csv` and `Tags.csv` in `~/.cache/embeval_tasks/manual/stackoverflow_stacksample/` before preparing. The script does not download this dataset.

## Task

| | |
|---|---|
| Input | Question body, converted from HTML to text |
| Target | List of tags, restricted to the 100 most common |
| Type | Multilabel |
| Columns | `id`, `text`, `target` |

## Preparation

HTML is converted to text. Block tags become line breaks, remaining tags are removed, and code and error text stay as plain text. Questions whose body is shorter than 50 characters are dropped, as are questions with none of the 100 most common tags. Duplicate bodies and duplicate ids are dropped.

## Splits

| Split | Rows |
|---|---|
| Train | 400,000 |
| Validation | 50,000 |
| Test | 50,000 |

500,000 questions are drawn at random from the filtered pool, seed 42. Each question carries a list of tags, so the draw leaves tags in whatever mix the sample contains.

## Scoring

Micro-F1 and macro-F1, at the probability cutoff that maximizes validation micro-F1, and precision at 3. The classifier is trained on frozen embeddings.

## Caveats

Tags outside the top 100 are removed, so a question keeps only the frequent tags it had. The body can mention a library or a language by name, which a lexical baseline can use directly.
