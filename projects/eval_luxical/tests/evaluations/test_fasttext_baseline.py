"""FastText baseline formatting, scoring, and recorded config."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from embeval.tasks.multilabel_classification.eval import (
    binarize_probabilities,
    choose_decision_threshold,
    multilabel_f1_scores,
)
from evaluations.fasttext_baseline import (
    DEFAULT_FASTTEXT,
    DEFAULT_MULTILABEL_FASTTEXT,
    FastTextConfig,
    _search_epochs,
    _write_training_file,
    binary_training_lines,
    fasttext_config,
    label_tokens,
    multilabel_fasttext_config,
    multilabel_training_lines,
    predict_binary_scores,
    predict_multiclass_labels,
    predict_multilabel_scores,
    run_multilabel_fasttext,
)


class _FakeFastTextBinding:
    """Single-line ``f.predict`` shape: pairs of ``(probability, label)``."""

    def predict(
        self,
        text: str,
        k: int,
        threshold: float,
        on_unicode_error: str,
    ) -> list[tuple[float, str]]:
        del threshold, on_unicode_error
        assert text.endswith("\n")
        line = text[:-1]
        if k == 2:
            assert line in {"hello <new_line> world", "second <new_line> line"}
            if line.startswith("hello"):
                return [(0.8, "__label__1"), (0.2, "__label__0")]
            return [(0.9, "__label__0"), (0.1, "__label__1")]
        if k == 1:
            assert line == "hello world"
            return [(0.7, "__label__news_topic")]
        assert line == "a <new_line> b"
        return [(0.2, "__label__joy"), (0.9, "__label__sadness")]


class FakeFastTextModel:
    def __init__(self) -> None:
        self.f = _FakeFastTextBinding()


def test_recorded_config_is_what_training_uses() -> None:
    assert DEFAULT_FASTTEXT.as_json() == DEFAULT_FASTTEXT.train_kwargs()
    assert fasttext_config(DEFAULT_FASTTEXT)["loss"] == "softmax"
    recorded = multilabel_fasttext_config(DEFAULT_MULTILABEL_FASTTEXT)
    assert recorded["loss"] == "ova"
    assert recorded["epoch"] == DEFAULT_MULTILABEL_FASTTEXT.epochs
    assert "decision_threshold" not in recorded


def test_training_lines_match_the_fasttext_format() -> None:
    binary = binary_training_lines(
        ["Hello\nWorld", "Second   Line"],
        np.array([True, False]),
    )
    assert binary == [
        "__label__1 hello <new_line> world\n",
        "__label__0 second line\n",
    ]
    tokens = label_tokens(["News Topic", "Sports"])
    assert tokens["News Topic"] == "News_Topic"
    lines = multilabel_training_lines(
        ["A", "B"],
        [["zeta", "alpha"], []],
        label_tokens(["alpha", "zeta"]),
    )
    assert lines == ["__label__alpha __label__zeta a\n"]
    from_parquet = multilabel_training_lines(
        ["A", "B"],
        [np.array(["zeta", "alpha"]), np.array([], dtype=object)],
        label_tokens(["alpha", "zeta"]),
    )
    assert from_parquet == ["__label__alpha __label__zeta a\n"]


def test_label_tokens_reject_collisions() -> None:
    with pytest.raises(ValueError, match="FastText token"):
        label_tokens(["foo bar", "foo_bar"])


def test_training_file_shuffles_class_blocks_in_a_fixed_order(tmp_path: Path) -> None:
    lines = [f"__label__{index // 10} row-{index}\n" for index in range(30)]
    path = tmp_path / "train.txt"
    _write_training_file(path, lines)
    written = path.read_text(encoding="utf-8").splitlines(keepends=True)
    assert written != lines
    assert sorted(written) == sorted(lines)
    labels = [line.split()[0] for line in written]
    assert labels != sorted(labels)
    again = tmp_path / "again.txt"
    _write_training_file(again, lines)
    assert again.read_text(encoding="utf-8") == path.read_text(encoding="utf-8")
    different_seed = tmp_path / "different_seed.txt"
    _write_training_file(different_seed, lines, seed=99)
    assert different_seed.read_text(encoding="utf-8") != path.read_text(
        encoding="utf-8"
    )
    assert FastTextConfig(seed=99).train_kwargs()["seed"] == 99


def test_epoch_search_stops_when_validation_stops_improving() -> None:
    scores = {1: 0.4, 2: 0.6, 4: 0.55, 8: 0.9}
    fitted: list[int] = []

    def fit(epoch: int) -> int:
        fitted.append(epoch)
        return epoch

    def score(model: int) -> tuple[float, dict[str, float]]:
        return scores[model], {"validation": scores[model]}

    model, config, metrics = _search_epochs(fit, score, FastTextConfig(epochs=32))
    assert fitted == [1, 2, 4]
    assert model == 2
    assert config.epochs == 2
    assert metrics == {"validation": 0.6}
    assert config.lr == DEFAULT_FASTTEXT.lr


def test_epoch_search_keeps_doubling_through_a_tie() -> None:
    scores = {1: 0.077, 2: 0.077, 4: 0.5, 8: 0.4}
    fitted: list[int] = []

    def fit(epoch: int) -> int:
        fitted.append(epoch)
        return epoch

    def score(model: int) -> tuple[float, dict[str, float]]:
        return scores[model], {"validation": scores[model]}

    model, config, metrics = _search_epochs(fit, score, FastTextConfig(epochs=32))
    assert fitted == [1, 2, 4, 8]
    assert model == 4
    assert config.epochs == 4
    assert metrics == {"validation": 0.5}


def test_epoch_search_stops_at_the_cap_while_validation_improves() -> None:
    def fit(epoch: int) -> int:
        return epoch

    def score(model: int) -> tuple[float, dict[str, float]]:
        return float(model), {}

    model, config, _metrics = _search_epochs(fit, score, FastTextConfig(epochs=8))
    assert model == 8
    assert config.epochs == 8


def test_epoch_search_rejects_a_nonpositive_cap() -> None:
    with pytest.raises(ValueError, match="epochs"):
        _search_epochs(
            lambda epoch: epoch, lambda model: (0.0, {}), FastTextConfig(epochs=0)
        )


def test_predictions_use_the_training_label_map() -> None:
    model = FakeFastTextModel()
    scores = predict_binary_scores(model, ["Hello\nWorld", "Second\nLine"])
    np.testing.assert_array_equal(scores, np.array([0.8, 0.1], dtype=np.float32))
    assert predict_multiclass_labels(
        model, ["Hello World"], {"news_topic": "News Topic"}
    ) == ["News Topic"]
    matrix = predict_multilabel_scores(
        model,
        ["A\nB"],
        ["joy", "sadness"],
        {"joy": "joy", "sadness": "sadness"},
    )
    np.testing.assert_array_equal(matrix, np.array([[0.2, 0.9]], dtype=np.float32))


def test_multilabel_epoch_search_uses_the_tuned_micro_f1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scores below 0.5 are misses at the old cutoff and hits after tuning."""
    y_validation = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.int32)
    probabilities = np.array(
        [[0.40, 0.10], [0.30, 0.05], [0.10, 0.35]], dtype=np.float32
    )
    by_text = {
        "va": probabilities[0],
        "vb": probabilities[1],
        "vc": probabilities[2],
        "te": np.array([0.40, 0.10], dtype=np.float32),
    }

    class _ScoredModel:
        class _Predict:
            @staticmethod
            def predict(
                text: str,
                k: int,
                threshold: float,
                on_unicode_error: str,
            ) -> list[tuple[float, str]]:
                del k, threshold, on_unicode_error
                row = by_text[text[:-1]]
                return [(float(row[0]), "__label__a"), (float(row[1]), "__label__b")]

        def __init__(self) -> None:
            self.f = self._Predict()

    captured: dict[str, object] = {}

    def capture_search(
        lines: list[str],
        score: Callable[[Any], tuple[float, dict[str, float]]],
        config: FastTextConfig,
    ) -> tuple[Any, FastTextConfig, dict[str, float]]:
        del lines
        objective, metrics = score(_ScoredModel())
        captured["objective"] = objective
        captured["metrics"] = metrics
        return _ScoredModel(), config, metrics

    monkeypatch.setattr(
        "evaluations.fasttext_baseline._fit_epoch_search", capture_search
    )
    train = pd.DataFrame({"text": ["train a", "train b"], "target": [["a"], ["b"]]})
    validation = pd.DataFrame(
        {"text": ["va", "vb", "vc"], "target": [["a"], ["a"], ["b"]]}
    )
    test = pd.DataFrame({"text": ["te"], "target": [["a"]]})
    result = run_multilabel_fasttext(train, validation, test)

    threshold = choose_decision_threshold(y_validation, probabilities)
    tuned_f1, _macro = multilabel_f1_scores(
        y_validation, binarize_probabilities(probabilities, threshold)
    )
    default_f1, _macro = multilabel_f1_scores(
        y_validation, binarize_probabilities(probabilities)
    )
    metrics = captured["metrics"]
    assert isinstance(metrics, dict)
    assert threshold < 0.5
    assert tuned_f1 > default_f1
    assert captured["objective"] == pytest.approx(tuned_f1)
    assert metrics["decision_threshold"] == threshold
    assert result.metrics["decision_threshold"] == threshold
    assert result.metrics["test_micro_f1"] > 0.0
