"""Repeatability of the epoch-wise TF-IDF linear fit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier

from evaluations.arxiv_subject import run_baselines as arxiv_run_baselines
from evaluations.common import DEFAULT_SEED, write_supervised_parquets
from evaluations.fasttext_baseline import FastTextBaseline, FastTextConfig
from evaluations.text_baselines import (
    DEFAULT_LOGISTIC,
    DEFAULT_SGD,
    TfidfConfig,
    _fit_tfidf_linear_classifier,
    _tfidf_linear_classifier,
    baselines_payload,
    logistic_tfidf_config,
    multilabel_tfidf_config,
    parse_baseline_args,
    run_seeded_baseline,
)


def test_epochwise_sgd_is_repeatable() -> None:
    random = np.random.RandomState(0)
    features = csr_matrix(random.rand(300, 20))
    labels = np.array(["a", "b", "c"])[random.randint(0, 3, size=300)]
    fitted = []
    for _ in range(2):
        # n_train selects the SGD path; the matrix itself stays small.
        model = _tfidf_linear_classifier(100_000)
        _fit_tfidf_linear_classifier(model, features, labels)
        fitted.append(model)
    first, second = fitted
    assert np.array_equal(first.coef_, second.coef_)
    assert np.array_equal(first.intercept_, second.intercept_)
    assert first.n_iter_ == second.n_iter_
    assert first.best_epoch_ == second.best_epoch_
    assert 1 <= first.best_epoch_ <= first.n_iter_ <= DEFAULT_SGD.max_epochs

    other_seed_model = _tfidf_linear_classifier(100_000, sgd_seed=99)
    _fit_tfidf_linear_classifier(other_seed_model, features, labels, sgd_seed=99)
    assert first.coef_ is not None and other_seed_model.coef_ is not None
    assert not np.allclose(first.coef_, other_seed_model.coef_)


def test_epoch_sgd_shuffles_inside_partial_fit() -> None:
    random = np.random.RandomState(0)
    features = csr_matrix(random.randn(200, 6))
    labels = np.array([0] * 100 + [1] * 100)
    classes = np.array([0, 1])
    shuffled = DEFAULT_SGD.estimator(100_000)
    assert shuffled.shuffle is True
    shuffled.random_state = np.random.RandomState(DEFAULT_SGD.seed)
    shuffled.partial_fit(features, labels, classes=classes)
    ordered = SGDClassifier(
        loss=DEFAULT_SGD.loss,
        alpha=DEFAULT_SGD.alpha(100_000),
        max_iter=1,
        tol=None,  # pyright: ignore[reportArgumentType]
        shuffle=False,
        n_jobs=1,
        random_state=DEFAULT_SGD.seed,
    )
    ordered.partial_fit(features, labels, classes=classes)
    assert shuffled.coef_ is not None and ordered.coef_ is not None
    assert not np.allclose(shuffled.coef_, ordered.coef_)


def test_logged_config_matches_the_estimators() -> None:
    tfidf = TfidfConfig(analyzer="char", ngram_range=(3, 5), max_features=1_000)
    small = logistic_tfidf_config(10, tfidf)
    logistic = DEFAULT_LOGISTIC.estimator()
    assert small["analyzer"] == tfidf.analyzer
    assert small["ngram_range"] == [3, 5]
    assert small["max_features"] == tfidf.max_features
    assert small["min_df"] == tfidf.min_df
    assert small["C"] == logistic.C
    assert small["max_iter"] == logistic.max_iter
    large_n = 100_000
    large = logistic_tfidf_config(large_n, tfidf)
    sgd = _tfidf_linear_classifier(large_n)
    assert isinstance(sgd, SGDClassifier)
    assert large["alpha"] == sgd.alpha
    assert large["loss"] == sgd.loss
    assert large["max_iter"] == DEFAULT_SGD.max_epochs
    assert large["n_iter_no_change"] == DEFAULT_SGD.patience
    multilabel = multilabel_tfidf_config(tfidf)
    assert multilabel["C"] == logistic.C
    assert "decision_threshold" not in multilabel


def test_parse_baseline_args_defaults_and_rejects_duplicates(tmp_path: Path) -> None:
    default_out = tmp_path / "baselines.json"
    seeds, out = parse_baseline_args("desc", default_out, [])
    assert seeds == (DEFAULT_SEED,)
    assert out == default_out

    custom_out = tmp_path / "multi.json"
    seeds, out = parse_baseline_args(
        "desc", default_out, ["--seeds", "42", "43", "44", "--output", str(custom_out)]
    )
    assert seeds == (42, 43, 44)
    assert out == custom_out

    with pytest.raises(ValueError, match="duplicates"):
        parse_baseline_args("desc", default_out, ["--seeds", "42", "42"])


def test_run_seeded_baseline_preserves_single_seed_and_aggregates_multi_seed() -> None:
    det_calls: list[int] = []

    def fit_det(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        det_calls.append(seed)
        return {"C": 1.0}, {"test_macro_f1": 0.8, "n_train": 100}

    single = run_seeded_baseline((42,), deterministic=True, fit_seed=fit_det)
    assert single == {
        "config": {"C": 1.0},
        "metrics": {"test_macro_f1": 0.8, "n_train": 100},
    }
    assert baselines_payload("demo", (42,), {"tfidf": single}) == {
        "task_id": "demo",
        "baselines": {"tfidf": single},
    }

    det_calls.clear()
    multi_det = run_seeded_baseline((42, 43, 44), deterministic=True, fit_seed=fit_det)
    assert det_calls == [42]
    assert multi_det == {
        "deterministic": True,
        "config": {"C": 1.0},
        "metrics": {"test_macro_f1": 0.8, "n_train": 100},
    }

    seeded_calls: list[int] = []
    by_seed = {42: 0.70, 43: 0.76, 44: 0.73}

    def fit_seeded(seed: int) -> tuple[dict[str, object], dict[str, float]]:
        seeded_calls.append(seed)
        return {"seed": seed}, {"test_macro_f1": by_seed[seed], "n_train": 100}

    multi_seeded = run_seeded_baseline(
        (42, 43, 44), deterministic=False, fit_seed=fit_seeded
    )
    assert seeded_calls == [42, 43, 44]
    summary = multi_seeded["metrics_summary"]
    assert isinstance(summary, dict)
    assert summary["n_train"] == 100
    f1_stats = summary["test_macro_f1"]
    assert isinstance(f1_stats, dict)
    assert f1_stats["mean"] == pytest.approx(0.73)
    assert f1_stats["min"] == pytest.approx(0.70)
    assert f1_stats["max"] == pytest.approx(0.76)
    assert f1_stats["range"] == pytest.approx(0.06)
    assert f1_stats["std"] == pytest.approx(0.03)


def test_task_run_baselines_cli_supports_multiple_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache" / "arxiv_subject"
    cache_dir.mkdir(parents=True)
    train = pd.DataFrame(
        {
            "id": [f"tr-{i}" for i in range(6)],
            "text": [
                "football match goal league",
                "soccer cup team striker",
                "parliament election vote minister",
                "senate policy bill government",
                "football club manager stadium",
                "election campaign party ballot",
            ],
            "target": ["sport", "sport", "politics", "politics", "sport", "politics"],
        }
    )
    val = pd.DataFrame(
        {
            "id": ["va-0", "va-1"],
            "text": ["football league goal", "election minister vote"],
            "target": ["sport", "politics"],
        }
    )
    test = pd.DataFrame(
        {
            "id": ["te-0", "te-1"],
            "text": ["soccer striker match", "parliament policy bill"],
            "target": ["sport", "politics"],
        }
    )
    write_supervised_parquets(cache_dir, train, val, test)
    monkeypatch.setattr(
        arxiv_run_baselines, "task_cache_dir", lambda _task_id: cache_dir
    )

    seen_seeds: list[int] = []

    def fake_fasttext(
        _train: pd.DataFrame,
        _val: pd.DataFrame,
        _test: pd.DataFrame,
        *,
        config: FastTextConfig,
    ) -> FastTextBaseline:
        seen_seeds.append(config.seed)
        score = 0.80 if config.seed == 42 else 0.90
        return FastTextBaseline(
            config=config,
            metrics={
                "validation_macro_f1": score,
                "validation_accuracy": score,
                "test_macro_f1": score,
                "test_accuracy": score,
                "n_train": len(_train),
                "n_validation": len(_val),
                "n_test": len(_test),
            },
        )

    monkeypatch.setattr(arxiv_run_baselines, "run_multiclass_fasttext", fake_fasttext)
    out_json = tmp_path / "multi_baselines.json"
    arxiv_run_baselines.main(["--seeds", "42", "43", "--output", str(out_json)])

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert seen_seeds == [42, 43]
    assert payload["task_id"] == "arxiv_subject"
    assert payload["seeds"] == [42, 43]
    assert payload["baselines"]["tfidf_logistic"]["deterministic"] is True
    ft_block = payload["baselines"]["fasttext"]
    assert [r["seed"] for r in ft_block["runs"]] == [42, 43]
    assert ft_block["metrics_summary"]["test_macro_f1"]["mean"] == pytest.approx(0.85)
    assert ft_block["metrics_summary"]["test_macro_f1"]["range"] == pytest.approx(0.10)
