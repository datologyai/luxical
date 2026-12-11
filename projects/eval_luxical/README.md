# embeval

Small file-based embedding evaluators for:

- binary / multiclass / multilabel classification
- paired document matching (dense and hashed character n-gram TF-IDF lexical)
- query/corpus IR retrieval

The package does not download data, manage caches, or discover tasks from a directory layout. You point it at explicit parquet files. Named dataset preparation lives under `evaluations/` and caches to `~/.cache/embeval_tasks/`.

## Install

```bash
cd projects/eval_luxical
uv sync
```

## Python API

Import from the `embeval` package. Binary classification returns the fitted model and train and test Gini. Paired document matching and IR retrieval evaluators return a `pandas.DataFrame` of metrics.

```python
from embeval import (
    TrainConfig,
    evaluate_binary_classification,
    evaluate_multiclass_classification,
    evaluate_multilabel_classification,
    evaluate_ir_retrieval,
    evaluate_paired_document_matching,
    evaluate_paired_document_matching_lexical,
    create_paired_document_dataset,
)
```

### Binary classification

Trains a small two-layer ReLU on the train parquet and returns the fitted model, predictions, and **Gini** on the train and test sets. By default,
`num_epochs=2`, `optimizer_lr=1e-2`, and `batch_size=4096`. Pass `validation_embeddings` to score that split. Early stopping stays off unless `TrainConfig.early_stopping_patience` is set; then that split selects the checkpoint and `result.early_stopping` is fully populated. Otherwise it is `None`.

```python
result = evaluate_binary_classification(
    train_embeddings="train_embeddings.parquet",
    test_embeddings="test_embeddings.parquet",
)
result.model
result.metrics_frame()

# Score the validation split, and select the checkpoint from it.
result = evaluate_binary_classification(
    train_embeddings="train_embeddings.parquet",
    validation_embeddings="validation_embeddings.parquet",
    test_embeddings="test_embeddings.parquet",
    train_config=TrainConfig(
        num_epochs=20,
        optimizer_lr=3e-3,
        batch_size=2048,
        early_stopping_patience=3,
    ),
)
result.early_stopping.best_epoch
```

### Multiclass classification

Frozen-featurization model. The validation split is scored after training, and it selects the checkpoint only when `TrainConfig.early_stopping_patience` is set. Parquet columns are `embedding` and a string `label`.

```python
mc = evaluate_multiclass_classification(
    train_embeddings="train.parquet",
    validation_embeddings="validation.parquet",
    test_embeddings="test.parquet",
)
```

### Multilabel classification

Frozen-featurization model. The validation split is scored after training, and it selects the checkpoint only when `TrainConfig.early_stopping_patience` is set. Parquet columns are `embedding` and a list-of-string `labels`.

```python
ml = evaluate_multilabel_classification(
    train_embeddings="train.parquet",
    validation_embeddings="validation.parquet",
    test_embeddings="test.parquet",
)
```

### Paired document matching

One embedding parquet; each `original_document_id` appears on exactly two rows (the two halves of a document). Evaluates whether the true partner appears within each matching depth. By default,
`matching_depths=(1, 10, 100, 1000, 10000)`.

```python
df = evaluate_paired_document_matching(embedding_parquet="split_embeddings.parquet")

df = evaluate_paired_document_matching_lexical(text_parquet="split_documents.parquet")
```

### IR retrieval

Query and corpus embedding parquets plus a qrels file; returns NDCG, MAP, recall, and precision at each **k**. By default,
`k_values=(1, 3, 5, 10, 100)`.

```python
df = evaluate_ir_retrieval(
    query_embeddings="query_embeddings.parquet",
    corpus_embeddings="corpus_embeddings.parquet",
    qrels="qrels.parquet",
)

# Custom cutoffs
df = evaluate_ir_retrieval(
    query_embeddings="query_embeddings.parquet",
    corpus_embeddings="corpus_embeddings.parquet",
    qrels="qrels.parquet",
    k_values=(1, 10, 100),
    show_progress=True,
)
```

### Printing or saving results

```python
from pathlib import Path

path = Path("results.csv")
path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(path, index=False)

# Or inspect without writing a file:
print(df.to_string(index=False))
```

## Data Contracts

### Classification

Text parquet:

```text
text: string
label: float or bool
```

Embedding parquet:

```text
embedding: fixed-size list<float32>
label: float or bool
```

Optional extra columns are ignored.

### Paired Document Matching

Paired text parquet:

```text
original_document_id: string
document_id: string
text: string
```

Paired embedding parquet:

```text
original_document_id: string
document_id: string
embedding: fixed-size list<float32>
```

Each `original_document_id` must appear exactly twice. Matching is evaluated against the other row with the same `original_document_id`.

### IR Retrieval

Query text parquet:

```text
id: string
text: string
```

Corpus text parquet:

```text
id: string
text: string
```

Qrels parquet:

```text
query_id: string
corpus_id: string
score: int
```

Query embedding parquet:

```text
id: string
embedding: fixed-size list<float32>
```

Corpus embedding parquet:

```text
id: string
embedding: fixed-size list<float32>
```

## Step By Step

### 1. Prepare text data

For classification and IR tasks, create your own parquet files matching the schemas above.

For paired document matching, build a paired dataset from a source parquet with `id,text`:

```python
from embeval import create_paired_document_dataset

create_paired_document_dataset(
    source_url="source.parquet",
    output_url="split_documents.parquet",
    split_mode="natural_language",
)
```

### 2. Generate embeddings

Embed the `text` column with your model of choice and write parquet files that preserve the required id columns.

### 3. Run evals in Python

Use the snippets in [Python API](#python-api) above, or a minimal end-to-end example:

```python
from pathlib import Path

from embeval import evaluate_binary_classification

result = evaluate_binary_classification(
    train_embeddings="train_embeddings.parquet",
    test_embeddings="test_embeddings.parquet",
)
out = Path("classification_results.csv")
out.parent.mkdir(parents=True, exist_ok=True)
result.metrics_frame().to_csv(out, index=False)
```

The same functions are defined on the task modules under `embeval.tasks`.

## Tests

```bash
cd projects/eval_luxical
uv run pytest tests -q
```
