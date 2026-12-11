# Programming language identification

Identify the language of a source file from its contents.

## What this tests

Whether an embedding of a code sample carries the language it is written in, without a filename, extension, or repository name. Closely related languages, especially JavaScript and TypeScript, and C and C++, are the interesting confusions. As with natural language identification, distinctive tokens can make this easy for a lexical baseline.

## Source

[CodeParrot GitHub Code](https://huggingface.co/datasets/codeparrot/github-code) (`codeparrot/github-code`). Languages published as parquet are read at commit `b88aff789d4fe05af7cd4faa78cdfe855930e40c` (`refs/convert/parquet`). Go and Rust are absent there, so they are read from the mixed export at commit `b5661e6b17396364b2bcf8e68977b0d28e1ebd19`. Files keep the licenses of their repositories.

## Task

| | |
|---|---|
| Input | Source file body |
| Target | One of ten languages |
| Type | Multiclass |
| Columns | `id`, `text`, `target` |

The labels are Python, JavaScript, TypeScript, Java, C++, C#, C, Go, Rust, and PHP. Markup and configuration files are not included, and there is no catch-all class.

## Preparation

Each language is streamed until 50,000 files are kept. The path is used only to require a matching extension. C keeps `.c` and drops headers. A leading shebang is removed. Files must be 20–400 lines, and no line may be longer than 1,000 characters, which drops most minified sources. Duplicate bodies are dropped. The path and repository name are not stored in `text`.

## Splits

| Split | Rows |
|---|---|
| Train | 400,000 |
| Validation | 50,001 |
| Test | 49,999 |

Files from the same repository stay in the same split. All 500,000 files are kept. Seed 42. Repositories are assigned to train, then validation, then test until those sets reach 400,000, 50,000, and 50,000 files. The repository that crosses a target is kept whole.

## Scoring

Accuracy and macro-F1 on a classifier trained on frozen embeddings. A character n-gram baseline is the right comparison.

## Caveats

The source assigns language from the file extension, so a misnamed or polyglot file gets the extension's label. The sample is a slice of GitHub, not a balanced view of every language that appears there.
