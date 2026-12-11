"""FastText supervised baselines for classification tasks.

Binary and multiclass use softmax. These label sets are small, so hierarchical
softmax is unnecessary. Multilabel uses FastText's one-vs-all loss, which
scores each label independently.

The epoch count is chosen on the validation split. Training starts at one
epoch and doubles while validation improves or ties, up to the config cap.
A tie keeps the search going: the first budgets can share a chance score
before a longer run fits. A drop stops the search and keeps the best model.
Each budget is a fresh run on the same training file: FastText decays the
learning rate to zero across the requested epoch count, so a short run is not
a prefix of a long one. The file is shuffled once before training. FastText
reads it in order, and several tasks store one class after another, so an
unshuffled file spends the end of the learning-rate schedule on a single
class. The recorded JSON is the kwargs of the run that was kept.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import MultiLabelBinarizer

from embeval.tasks.binary_classification.eval_metrics import binary_classification_gini
from embeval.tasks.multilabel_classification.eval import (
    choose_decision_threshold,
    precision_at_k,
)
from evaluations.common import DEFAULT_SEED, as_series

logger = logging.getLogger(__name__)

_LABEL_PREFIX = "__label__"
_NEWLINE_TOKEN = " <NEW_LINE> "
FastTextLoss = Literal["softmax", "ova"]


@dataclass(frozen=True, kw_only=True)
class FastTextConfig:
    # Largest epoch budget the validation search may train. Learning rate 1.0
    # and word n-grams of 2 are the supervised settings from the FastText
    # tutorial. Epoch 10 at learning rate 0.1 stays near chance on the small tasks.
    epochs: int = 32
    lr: float = 1.0
    word_ngrams: int = 2
    min_count: int = 5
    bucket: int = 500_000
    loss: FastTextLoss = "softmax"
    thread: int = 1
    seed: int = DEFAULT_SEED

    def train_kwargs(self) -> dict[str, int | float | str]:
        return {
            "epoch": self.epochs,
            "lr": self.lr,
            "wordNgrams": self.word_ngrams,
            "minCount": self.min_count,
            "bucket": self.bucket,
            "loss": self.loss,
            "thread": self.thread,
            "seed": self.seed,
        }

    def as_json(self) -> dict[str, int | float | str]:
        return self.train_kwargs()


DEFAULT_FASTTEXT = FastTextConfig()
DEFAULT_MULTILABEL_FASTTEXT = FastTextConfig(loss="ova")


@dataclass(frozen=True, kw_only=True)
class FastTextBaseline:
    """The epoch budget that won validation, and the metrics for that model."""

    config: FastTextConfig
    metrics: dict[str, float]


def fasttext_config(config: FastTextConfig = DEFAULT_FASTTEXT) -> dict[str, object]:
    """JSON for a binary or multiclass FastText fit."""
    return dict(config.as_json())


def multilabel_fasttext_config(
    config: FastTextConfig = DEFAULT_MULTILABEL_FASTTEXT,
) -> dict[str, object]:
    """JSON for the one-vs-all FastText fit.

    The probability cutoff is chosen on validation while scoring, so it is
    recorded with the metrics rather than with these training kwargs.
    """
    return dict(config.as_json())


def normalize_text(text: str) -> str:
    text = re.sub(r"\r?\n", _NEWLINE_TOKEN, text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def label_token(label: str) -> str:
    """Turn a label into one FastText token.

    FastText splits on whitespace and treats ``__label__`` as a label marker,
    so both are removed from the token.
    """
    token = re.sub(r"\s+", "_", str(label).strip())
    token = token.replace(_LABEL_PREFIX, "_")
    if not token:
        raise ValueError(f"Label {label!r} cannot be a FastText label.")
    return token


def label_tokens(labels: list[str]) -> dict[str, str]:
    """Map each original label to a unique FastText token."""
    label_to_token: dict[str, str] = {}
    token_to_label: dict[str, str] = {}
    for label in labels:
        token = label_token(label)
        previous = token_to_label.get(token)
        if previous is not None and previous != label:
            raise ValueError(
                f"Labels {previous!r} and {label!r} both become FastText token {token!r}."
            )
        token_to_label[token] = label
        label_to_token[label] = token
    return label_to_token


def binary_training_lines(texts: list[str], labels: NDArray[np.bool_]) -> list[str]:
    return [
        f"{_LABEL_PREFIX}{int(label)} {normalize_text(text)}\n"
        for text, label in zip(texts, labels, strict=True)
    ]


def multiclass_training_lines(
    texts: list[str],
    labels: list[str],
    label_to_token: dict[str, str],
) -> list[str]:
    return [
        f"{_LABEL_PREFIX}{label_to_token[label]} {normalize_text(text)}\n"
        for text, label in zip(texts, labels, strict=True)
    ]


def _as_label_row(value: object) -> list[str]:
    """Parquet list columns reload as ndarrays, which cannot be tested with ``not``."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, list):
        raise TypeError(f"Expected a list of labels, got {type(value).__name__}.")
    return [str(label) for label in value]


def multilabel_training_lines(
    texts: list[str],
    label_rows: Sequence[Sequence[str] | NDArray[Any]],
    label_to_token: dict[str, str],
) -> list[str]:
    lines: list[str] = []
    skipped = 0
    for text, labels in zip(texts, label_rows, strict=True):
        labels = _as_label_row(labels)
        if not labels:
            skipped += 1
            continue
        tokens = sorted({label_to_token[label] for label in labels})
        prefix = " ".join(f"{_LABEL_PREFIX}{token}" for token in tokens)
        lines.append(f"{prefix} {normalize_text(text)}\n")
    if skipped:
        logger.info("Skipped %d FastText training rows with no labels.", skipped)
    if not lines:
        raise ValueError("FastText training data has no labeled rows.")
    return lines


def _import_fasttext() -> Any:
    try:
        import fasttext
    except ImportError as exc:
        raise ImportError(
            "fasttext is required for the FastText baseline. "
            "Install the fasttext extra."
        ) from exc
    return fasttext


def _train_file(path: Path, config: FastTextConfig) -> Any:
    fasttext = _import_fasttext()
    return fasttext.train_supervised(input=str(path), **config.train_kwargs())


def _write_training_file(
    path: Path, lines: list[str], *, seed: int = DEFAULT_SEED
) -> None:
    """Write ``lines`` in one fixed shuffle.

    The same order is reused for every epoch budget. FastText rereads this
    file from the top on every pass.
    """
    order = np.random.RandomState(seed).permutation(len(lines))
    path.write_text("".join(lines[int(index)] for index in order), encoding="utf-8")


def train_fasttext(lines: list[str], config: FastTextConfig) -> Any:
    with TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "train.txt"
        _write_training_file(path, lines, seed=config.seed)
        return _train_file(path, config)


def _search_epochs(
    fit: Callable[[int], Any],
    score: Callable[[Any], tuple[float, dict[str, float]]],
    config: FastTextConfig,
) -> tuple[Any, FastTextConfig, dict[str, float]]:
    """Double the epoch budget while validation improves. Keep the best model.

    ``fit`` receives the epoch count and must train a new model on the same
    data. The returned config records the epoch that was kept.
    """
    if config.epochs < 1:
        raise ValueError(f"epochs must be positive, got {config.epochs}.")
    # A tie is not a reason to stop. Early budgets can sit on the same chance
    # score until a longer run actually fits, and that longer run is a new
    # trajectory rather than a continuation of the tied one.
    epoch = 1
    best_epoch = 1
    best_model = fit(best_epoch)
    best_objective, best_metrics = score(best_model)
    logger.info("FastText epoch %d validation=%.6f", best_epoch, best_objective)
    while epoch * 2 <= config.epochs:
        epoch *= 2
        candidate = fit(epoch)
        objective, metrics = score(candidate)
        logger.info("FastText epoch %d validation=%.6f", epoch, objective)
        if objective > best_objective:
            best_model = candidate
            best_objective = objective
            best_metrics = metrics
            best_epoch = epoch
            continue
        if objective < best_objective:
            logger.info(
                "FastText kept epoch %d (validation %.6f); epoch %d was worse.",
                best_epoch,
                best_objective,
                epoch,
            )
            break
        logger.info(
            "FastText epoch %d tied validation %.6f; trying a longer budget.",
            epoch,
            objective,
        )
    else:
        logger.info("FastText kept epoch %d at the search cap.", best_epoch)
    return best_model, replace(config, epochs=best_epoch), best_metrics


def _fit_epoch_search(
    lines: list[str],
    score: Callable[[Any], tuple[float, dict[str, float]]],
    config: FastTextConfig,
) -> tuple[Any, FastTextConfig, dict[str, float]]:
    """Train every candidate from one shared FastText training file."""
    with TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "train.txt"
        _write_training_file(path, lines, seed=config.seed)
        return _search_epochs(
            lambda epoch: _train_file(path, replace(config, epochs=epoch)),
            score,
            config,
        )


def _prepared_texts(texts: list[str]) -> list[str]:
    return [normalize_text(text) for text in texts]


def _predict_prepared(
    model: Any, texts: list[str], k: int
) -> tuple[list[tuple[str, ...]], list[tuple[float, ...]]]:
    """Predict one already-normalized line at a time.

    ``predict`` on a list goes through ``multilinePredict``, which repeats the
    top label's probability for every returned label. Binary and one-vs-all
    scores need the per-label values from the single-line call.
    """
    label_rows: list[tuple[str, ...]] = []
    score_rows: list[tuple[float, ...]] = []
    predict = model.f.predict
    for text in texts:
        pairs = predict(text + "\n", k, 0.0, "strict")
        if not pairs:
            label_rows.append(())
            score_rows.append(())
            continue
        scores, labels = zip(*pairs)
        label_rows.append(tuple(str(label) for label in labels))
        score_rows.append(tuple(float(score) for score in scores))
    return label_rows, score_rows


def predict_binary_scores(model: Any, texts: list[str]) -> NDArray[np.float32]:
    """Positive-class probability for binary ``__label__0`` / ``__label__1`` models."""
    return _positive_scores(model, _prepared_texts(texts))


def _positive_scores(model: Any, texts: list[str]) -> NDArray[np.float32]:
    pred_labels, pred_scores = _predict_prepared(model, texts, k=2)
    scores = np.zeros(len(texts), dtype=np.float32)
    positive = f"{_LABEL_PREFIX}1"
    for index, (labels, label_scores) in enumerate(zip(pred_labels, pred_scores)):
        label_to_score = dict(zip(labels, label_scores, strict=True))
        scores[index] = np.float32(label_to_score.get(positive, 0.0))
    return scores


def predict_multiclass_labels(
    model: Any,
    texts: list[str],
    token_to_label: dict[str, str],
) -> list[str]:
    return _multiclass_labels(model, _prepared_texts(texts), token_to_label)


def _multiclass_labels(
    model: Any,
    texts: list[str],
    token_to_label: dict[str, str],
) -> list[str]:
    pred_labels, _pred_scores = _predict_prepared(model, texts, k=1)
    predicted: list[str] = []
    for labels in pred_labels:
        if not labels:
            raise ValueError("FastText returned no label.")
        token = labels[0].removeprefix(_LABEL_PREFIX)
        try:
            predicted.append(token_to_label[token])
        except KeyError as exc:
            raise ValueError(
                f"FastText predicted unknown label token {token!r}."
            ) from exc
    return predicted


def predict_multilabel_scores(
    model: Any,
    texts: list[str],
    classes: list[str],
    label_to_token: dict[str, str],
) -> NDArray[np.float32]:
    """Score every class. Missing predictions stay at zero."""
    return _multilabel_scores(model, _prepared_texts(texts), classes, label_to_token)


def _multilabel_scores(
    model: Any,
    texts: list[str],
    classes: list[str],
    label_to_token: dict[str, str],
) -> NDArray[np.float32]:
    token_to_column = {
        label_to_token[label]: index for index, label in enumerate(classes)
    }
    pred_labels, pred_scores = _predict_prepared(model, texts, k=-1)
    scores = np.zeros((len(texts), len(classes)), dtype=np.float32)
    for row, (labels, row_scores) in enumerate(zip(pred_labels, pred_scores)):
        for label, score in zip(labels, row_scores, strict=True):
            token = label.removeprefix(_LABEL_PREFIX)
            column = token_to_column.get(token)
            if column is None:
                continue
            scores[row, column] = np.float32(score)
    return scores


def _split_sizes(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame
) -> dict[str, float]:
    return {
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
    }


def _binary_validation_metrics(
    scores: NDArray[np.float32], y: NDArray[np.float64]
) -> tuple[float, dict[str, float]]:
    roc_auc = float(roc_auc_score(y, scores))
    gini = float(binary_classification_gini(y.astype(np.int32), scores))
    return roc_auc, {"validation_roc_auc": roc_auc, "validation_gini": gini}


def run_binary_fasttext(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config: FastTextConfig = DEFAULT_FASTTEXT,
) -> FastTextBaseline:
    """Pick an epoch budget on validation ROC AUC, then score that model."""
    y_train = train["target"].astype(float).to_numpy() > 0.5
    lines = binary_training_lines(train["text"].astype(str).tolist(), y_train)
    validation_text = _prepared_texts(validation["text"].astype(str).tolist())
    test_text = _prepared_texts(test["text"].astype(str).tolist())
    y_validation = validation["target"].astype(float).to_numpy()
    y_test = test["target"].astype(float).to_numpy()

    def score_validation(model: Any) -> tuple[float, dict[str, float]]:
        return _binary_validation_metrics(
            _positive_scores(model, validation_text), y_validation
        )

    _model, chosen, validation_metrics = _fit_epoch_search(
        lines, score_validation, config
    )
    test_scores = _positive_scores(_model, test_text)
    metrics = {
        **validation_metrics,
        "test_roc_auc": float(roc_auc_score(y_test, test_scores)),
        "test_gini": float(
            binary_classification_gini(y_test.astype(np.int32), test_scores)
        ),
        **_split_sizes(train, validation, test),
    }
    return FastTextBaseline(config=chosen, metrics=metrics)


def _multiclass_validation_metrics(
    predicted: list[str], y: pd.Series
) -> tuple[float, dict[str, float]]:
    macro_f1 = float(f1_score(y, predicted, average="macro"))
    accuracy = float(accuracy_score(y, predicted))
    return macro_f1, {
        "validation_macro_f1": macro_f1,
        "validation_accuracy": accuracy,
    }


def run_multiclass_fasttext(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config: FastTextConfig = DEFAULT_FASTTEXT,
) -> FastTextBaseline:
    """Pick an epoch budget on validation macro F1, then score that model."""
    y_train = train["target"].astype(str).tolist()
    label_to_token = label_tokens(sorted(set(y_train)))
    token_to_label = {token: label for label, token in label_to_token.items()}
    lines = multiclass_training_lines(
        train["text"].astype(str).tolist(), y_train, label_to_token
    )
    validation_text = _prepared_texts(validation["text"].astype(str).tolist())
    test_text = _prepared_texts(test["text"].astype(str).tolist())
    y_validation = as_series(validation["target"]).astype(str)
    y_test = as_series(test["target"]).astype(str)

    def score_validation(model: Any) -> tuple[float, dict[str, float]]:
        return _multiclass_validation_metrics(
            _multiclass_labels(model, validation_text, token_to_label),
            y_validation,
        )

    _model, chosen, validation_metrics = _fit_epoch_search(
        lines, score_validation, config
    )
    test_pred = _multiclass_labels(_model, test_text, token_to_label)
    metrics = {
        **validation_metrics,
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro")),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        **_split_sizes(train, validation, test),
    }
    return FastTextBaseline(config=chosen, metrics=metrics)


def _multilabel_f1_metrics(
    y: NDArray[np.int32],
    scores: NDArray[np.float32],
    *,
    prefix: str,
    threshold: float,
) -> dict[str, float]:
    predicted = (scores >= threshold).astype(np.int32)
    return {
        f"{prefix}_micro_f1": float(
            f1_score(
                y,
                predicted,
                average="micro",
                zero_division=0.0,  # pyright: ignore[reportArgumentType]
            )
        ),
        f"{prefix}_macro_f1": float(
            f1_score(
                y,
                predicted,
                average="macro",
                zero_division=0.0,  # pyright: ignore[reportArgumentType]
            )
        ),
        f"{prefix}_precision_at_3": precision_at_k(y, scores),
    }


def run_multilabel_fasttext(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config: FastTextConfig = DEFAULT_MULTILABEL_FASTTEXT,
) -> FastTextBaseline:
    """Pick an epoch budget on validation micro F1, then score that model."""
    train_labels = [_as_label_row(row) for row in train["target"].tolist()]
    validation_labels = [_as_label_row(row) for row in validation["target"].tolist()]
    test_labels = [_as_label_row(row) for row in test["target"].tolist()]
    binarizer = MultiLabelBinarizer()
    binarizer.fit(train_labels)
    y_validation = np.asarray(binarizer.transform(validation_labels), dtype=np.int32)
    y_test = np.asarray(binarizer.transform(test_labels), dtype=np.int32)
    classes = [str(label) for label in binarizer.classes_]
    label_to_token = label_tokens(classes)
    lines = multilabel_training_lines(
        train["text"].astype(str).tolist(),
        train_labels,
        label_to_token,
    )
    validation_text = _prepared_texts(validation["text"].astype(str).tolist())
    test_text = _prepared_texts(test["text"].astype(str).tolist())

    def score_validation(model: Any) -> tuple[float, dict[str, float]]:
        scores = _multilabel_scores(model, validation_text, classes, label_to_token)
        threshold = choose_decision_threshold(y_validation, scores)
        metrics = _multilabel_f1_metrics(
            y_validation,
            scores,
            prefix="validation",
            threshold=threshold,
        )
        metrics["decision_threshold"] = threshold
        return metrics["validation_micro_f1"], metrics

    _model, chosen, validation_metrics = _fit_epoch_search(
        lines, score_validation, config
    )
    test_metrics = _multilabel_f1_metrics(
        y_test,
        _multilabel_scores(_model, test_text, classes, label_to_token),
        prefix="test",
        threshold=float(validation_metrics["decision_threshold"]),
    )
    return FastTextBaseline(
        config=chosen,
        metrics={
            **validation_metrics,
            **test_metrics,
            **_split_sizes(train, validation, test),
        },
    )
