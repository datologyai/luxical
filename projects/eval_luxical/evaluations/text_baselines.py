"""Shared text baselines for supervised evaluation tasks."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from embeval.tasks.binary_classification.eval_metrics import binary_classification_gini
from embeval.tasks.multilabel_classification.eval import (
    choose_decision_threshold,
    precision_at_k,
)
from evaluations.common import DEFAULT_SEED

logger = logging.getLogger(__name__)

Analyzer = Literal["word", "char", "char_wb"]
# Batch logistic regression on pools this large spends tens of GB and tens of minutes.
_LARGE_POOL_MIN_ROWS = 100_000
_COUNT_METRIC_KEYS = frozenset({"n_train", "n_validation", "n_test"})


@dataclass(frozen=True, kw_only=True)
class TfidfConfig:
    analyzer: Analyzer = "word"
    ngram_range: tuple[int, int] = (1, 2)
    max_features: int = 100_000
    min_df: int = 2

    def as_json(self) -> dict[str, object]:
        return {
            "analyzer": self.analyzer,
            "ngram_range": list(self.ngram_range),
            "max_features": self.max_features,
            "min_df": self.min_df,
        }


@dataclass(frozen=True, kw_only=True)
class LogisticConfig:
    C: float = 1.0
    max_iter: int = 2_000

    def estimator(self) -> LogisticRegression:
        return LogisticRegression(max_iter=self.max_iter, C=self.C)

    def as_json(self) -> dict[str, float | int]:
        return {"C": self.C, "max_iter": self.max_iter}


@dataclass(frozen=True, kw_only=True)
class SgdEpochConfig:
    """One shared early-stop over one-vs-rest SGD, one epoch at a time."""

    loss: Literal["log_loss"] = "log_loss"
    max_epochs: int = 40
    # Epochs without a strict drop in mean training log loss before restoring the best one.
    # A fixed margin is the wrong scale here: later epochs can be better by less than 1e-3.
    patience: int = 5
    seed: int = 42
    n_jobs: int = -1

    def alpha(self, n_train: int) -> float:
        return 1.0 / max(n_train, 1)

    def estimator(self, n_train: int) -> SGDClassifier:
        # Each partial_fit is one epoch. sklearn's tol would stop each class alone.
        return SGDClassifier(
            loss=self.loss,
            alpha=self.alpha(n_train),
            max_iter=1,
            tol=None,  # pyright: ignore[reportArgumentType]
            # partial_fit runs this shuffle inside the epoch. The caller keeps
            # a RandomState so the next epoch does not repeat it.
            shuffle=True,
            n_jobs=self.n_jobs,
            random_state=self.seed,
        )

    def as_json(self, n_train: int) -> dict[str, float | int | str]:
        return {
            "loss": self.loss,
            "alpha": self.alpha(n_train),
            "max_iter": self.max_epochs,
            "n_iter_no_change": self.patience,
        }


DEFAULT_LOGISTIC = LogisticConfig()
DEFAULT_SGD = SgdEpochConfig()


def uses_epoch_sgd(n_train: int) -> bool:
    return n_train >= _LARGE_POOL_MIN_ROWS


_uses_epoch_sgd = uses_epoch_sgd


def _tfidf_linear_classifier(
    n_train: int, *, sgd_seed: int = DEFAULT_SGD.seed
) -> LogisticRegression | SGDClassifier:
    """Linear classifier on TF-IDF features, shared by binary and multiclass."""
    if _uses_epoch_sgd(n_train):
        return replace(DEFAULT_SGD, seed=sgd_seed).estimator(n_train)
    return DEFAULT_LOGISTIC.estimator()


def logistic_tfidf_config(
    n_train: int,
    tfidf: TfidfConfig = TfidfConfig(),
) -> dict[str, object]:
    """JSON for a binary or multiclass TF-IDF fit of ``n_train`` rows."""
    classifier: dict[str, object]
    if _uses_epoch_sgd(n_train):
        classifier = dict(DEFAULT_SGD.as_json(n_train))
    else:
        classifier = dict(DEFAULT_LOGISTIC.as_json())
    return {**tfidf.as_json(), **classifier}


def multilabel_tfidf_config(
    tfidf: TfidfConfig = TfidfConfig(),
) -> dict[str, object]:
    """JSON for the one-vs-rest logistic TF-IDF fit."""
    return {
        **tfidf.as_json(),
        **DEFAULT_LOGISTIC.as_json(),
    }


def _fit_tfidf_linear_classifier(
    model: LogisticRegression | SGDClassifier,
    x: Any,
    y: np.ndarray,
    *,
    sgd_seed: int | None = None,
) -> None:
    """Fit a small-pool logistic model, or a large-pool SGD model one epoch at a time."""
    if not isinstance(model, SGDClassifier):
        model.fit(x, y)
        return
    # An int seed would restart the same shuffle on every partial_fit.
    resolved_seed = (
        sgd_seed
        if sgd_seed is not None
        else (
            model.random_state
            if isinstance(model.random_state, int)
            else DEFAULT_SGD.seed
        )
    )
    model.random_state = np.random.RandomState(resolved_seed)
    classes = np.unique(y)
    best_loss = float("inf")
    best_epoch = 0
    best_coef: np.ndarray | None = None
    best_intercept: np.ndarray | None = None
    epochs_without_improvement = 0
    epochs_run = 0
    for epoch in range(1, DEFAULT_SGD.max_epochs + 1):
        model.partial_fit(x, y, classes=classes)
        epochs_run = epoch
        loss = float(
            log_loss(
                y,
                model.predict_proba(x),
                labels=model.classes_,  # pyright: ignore[reportAttributeAccessIssue]
            )
        )
        if loss < best_loss:
            best_loss = loss
            best_epoch = epoch
            best_coef = np.array(model.coef_, copy=True)
            best_intercept = np.array(model.intercept_, copy=True)
            epochs_without_improvement = 0
            continue
        epochs_without_improvement += 1
        if epochs_without_improvement >= DEFAULT_SGD.patience:
            break
    if best_coef is None or best_intercept is None:
        raise RuntimeError("SGD epoch loop produced no coefficients.")
    model.coef_ = best_coef
    model.intercept_ = best_intercept
    model.n_iter_ = epochs_run
    model.best_epoch_ = best_epoch  # pyright: ignore[reportAttributeAccessIssue]
    logger.info(
        "SGD trained %d epochs, restored epoch %d, train_log_loss=%.6f",
        epochs_run,
        best_epoch,
        best_loss,
    )


def _positive_class_index(classes: np.ndarray) -> int:
    for index, label in enumerate(classes):
        if float(label) == 1.0:
            return index
    raise ValueError(f"Binary classes must include 1, got {list(classes)}.")


def _vectorizer(config: TfidfConfig) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=config.analyzer,
        ngram_range=config.ngram_range,
        max_features=config.max_features,
        min_df=config.min_df,
        lowercase=True,
    )


def run_binary_tfidf_logistic(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config: TfidfConfig = TfidfConfig(),
    sgd_seed: int = DEFAULT_SGD.seed,
) -> dict[str, float]:
    vec = _vectorizer(config)
    x_train = vec.fit_transform(train["text"].astype(str))
    x_val = vec.transform(validation["text"].astype(str))
    x_test = vec.transform(test["text"].astype(str))
    y_train = train["target"].astype(str)
    y_val = validation["target"].astype(float).to_numpy()
    y_test = test["target"].astype(float).to_numpy()
    model = _tfidf_linear_classifier(len(train), sgd_seed=sgd_seed)
    _fit_tfidf_linear_classifier(model, x_train, y_train.to_numpy(), sgd_seed=sgd_seed)
    positive = _positive_class_index(
        np.asarray(model.classes_)  # pyright: ignore[reportAttributeAccessIssue]
    )
    val_scores = model.predict_proba(x_val)[:, positive]
    test_scores = model.predict_proba(x_test)[:, positive]
    return {
        "validation_roc_auc": float(roc_auc_score(y_val, val_scores)),
        "validation_gini": float(
            binary_classification_gini(
                y_val.astype(np.int32), val_scores.astype(np.float32)
            )
        ),
        "test_roc_auc": float(roc_auc_score(y_test, test_scores)),
        "test_gini": float(
            binary_classification_gini(
                y_test.astype(np.int32), test_scores.astype(np.float32)
            )
        ),
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
    }


def run_multiclass_tfidf_logistic(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config: TfidfConfig = TfidfConfig(),
    sgd_seed: int = DEFAULT_SGD.seed,
) -> dict[str, float]:
    vec = _vectorizer(config)
    x_train = vec.fit_transform(train["text"].astype(str))
    x_val = vec.transform(validation["text"].astype(str))
    x_test = vec.transform(test["text"].astype(str))
    y_train = train["target"].astype(str)
    y_val = validation["target"].astype(str)
    y_test = test["target"].astype(str)
    model = _tfidf_linear_classifier(len(train), sgd_seed=sgd_seed)
    _fit_tfidf_linear_classifier(model, x_train, y_train.to_numpy(), sgd_seed=sgd_seed)
    val_pred = model.predict(x_val)
    test_pred = model.predict(x_test)
    return {
        "validation_macro_f1": float(f1_score(y_val, val_pred, average="macro")),
        "validation_accuracy": float(accuracy_score(y_val, val_pred)),
        "test_macro_f1": float(f1_score(y_test, test_pred, average="macro")),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
    }


def run_multilabel_tfidf_logistic(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config: TfidfConfig = TfidfConfig(),
) -> dict[str, float]:
    mlb = MultiLabelBinarizer()
    y_train = mlb.fit_transform(train["target"].tolist())
    y_val = mlb.transform(validation["target"].tolist())
    y_test = mlb.transform(test["target"].tolist())
    vec = _vectorizer(config)
    x_train = vec.fit_transform(train["text"].astype(str))
    x_val = vec.transform(validation["text"].astype(str))
    x_test = vec.transform(test["text"].astype(str))
    model = OneVsRestClassifier(DEFAULT_LOGISTIC.estimator(), n_jobs=-1)
    model.fit(x_train, y_train)
    val_score = model.predict_proba(x_val)
    test_score = model.predict_proba(x_test)
    if isinstance(val_score, list):
        val_score = np.column_stack(val_score)
        test_score = np.column_stack(test_score)
    val_score = np.asarray(val_score, dtype=np.float32)
    test_score = np.asarray(test_score, dtype=np.float32)
    y_val_labels = np.asarray(y_val, dtype=np.int32)
    y_test_labels = np.asarray(y_test, dtype=np.int32)
    decision_threshold = choose_decision_threshold(y_val_labels, val_score)
    val_pred = (val_score >= decision_threshold).astype(np.int32)
    test_pred = (test_score >= decision_threshold).astype(np.int32)
    return {
        "validation_micro_f1": float(
            f1_score(
                y_val_labels,
                val_pred,
                average="micro",
                zero_division=0.0,  # pyright: ignore[reportArgumentType]
            )
        ),
        "validation_macro_f1": float(
            f1_score(
                y_val_labels,
                val_pred,
                average="macro",
                zero_division=0.0,  # pyright: ignore[reportArgumentType]
            )
        ),
        "validation_precision_at_3": precision_at_k(y_val_labels, val_score),
        "test_micro_f1": float(
            f1_score(
                y_test_labels,
                test_pred,
                average="micro",
                zero_division=0.0,  # pyright: ignore[reportArgumentType]
            )
        ),
        "test_macro_f1": float(
            f1_score(
                y_test_labels,
                test_pred,
                average="macro",
                zero_division=0.0,  # pyright: ignore[reportArgumentType]
            )
        ),
        "test_precision_at_3": precision_at_k(y_test_labels, test_score),
        "decision_threshold": decision_threshold,
        "n_train": int(len(train)),
        "n_validation": int(len(validation)),
        "n_test": int(len(test)),
    }


def load_supervised_splits(
    cache_dir: PathLike,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache = Path(cache_dir)
    return (
        pd.read_parquet(cache / "train.parquet"),
        pd.read_parquet(cache / "validation.parquet"),
        pd.read_parquet(cache / "test.parquet"),
    )


def parse_baseline_args(
    description: str | None,
    default_output: Path,
    argv: list[str] | None = None,
) -> tuple[tuple[int, ...], Path]:
    """Parse ``--seeds`` and ``--output`` for a task ``run_baselines`` module."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[DEFAULT_SEED],
        help="Random seeds for stochastic baselines (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Destination JSON path (default: checked-in baselines.json).",
    )
    args = parser.parse_args(argv)
    seeds = tuple(int(seed) for seed in args.seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--seeds must not contain duplicates, got {list(seeds)}.")
    return seeds, Path(args.output)


def summarize_seed_metrics(
    metrics_runs: Sequence[dict[str, float]],
) -> dict[str, object]:
    """Aggregate per-seed baseline metric dicts into mean/std/min/max/range."""
    if not metrics_runs:
        raise ValueError("metrics_runs must not be empty.")
    summary: dict[str, object] = {}
    for key in metrics_runs[0]:
        values = np.asarray([float(run[key]) for run in metrics_runs], dtype=np.float64)
        if key in _COUNT_METRIC_KEYS and np.all(values == values[0]):
            summary[key] = int(values[0])
            continue
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": std,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "range": float(np.max(values) - np.min(values)),
        }
    return summary


def run_seeded_baseline(
    seeds: Sequence[int],
    *,
    deterministic: bool,
    fit_seed: Callable[[int], tuple[dict[str, object], dict[str, float]]],
) -> dict[str, object]:
    """Run one baseline across ``seeds``, skipping duplicate fits when deterministic."""
    if not seeds:
        raise ValueError("seeds must not be empty.")
    if len(seeds) == 1:
        config, metrics = fit_seed(int(seeds[0]))
        return {"config": config, "metrics": metrics}
    if deterministic:
        config, metrics = fit_seed(int(seeds[0]))
        return {"deterministic": True, "config": config, "metrics": metrics}

    runs: list[dict[str, object]] = []
    metrics_list: list[dict[str, float]] = []
    for raw_seed in seeds:
        seed = int(raw_seed)
        config, metrics = fit_seed(seed)
        runs.append({"seed": seed, "config": config, "metrics": metrics})
        metrics_list.append(metrics)
    return {
        "runs": runs,
        "metrics_summary": summarize_seed_metrics(metrics_list),
    }


def baselines_payload(
    task_id: str,
    seeds: Sequence[int],
    baselines: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Build the single-seed or multi-seed ``baselines.json`` record."""
    if not seeds:
        raise ValueError("seeds must not be empty.")
    if len(seeds) == 1:
        return {"task_id": task_id, "baselines": baselines}
    return {
        "task_id": task_id,
        "seeds": [int(seed) for seed in seeds],
        "baselines": baselines,
    }
