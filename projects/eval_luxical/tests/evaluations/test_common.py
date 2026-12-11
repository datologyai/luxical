"""Unit tests for evaluations.common helpers."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from evaluations.common import (
    LARGE_POOL_THRESHOLD,
    LARGE_TEST_SIZE,
    LARGE_TRAIN_SIZE,
    LARGE_VAL_SIZE,
    deduplicate_supervised_pool,
    download_prepared_dataset,
    split_multilabel_stratified,
    split_supervised_pool,
    task_cache_dir,
    write_json,
    write_supervised_parquets,
)


def test_split_supervised_pool_small_802010() -> None:
    frame = pd.DataFrame(
        {
            "id": [f"i{i}" for i in range(100)],
            "text": [f"text {i}" for i in range(100)],
            "target": ["a" if i % 2 == 0 else "b" for i in range(100)],
        }
    )
    train, validation, test = split_supervised_pool(frame, seed=0)
    assert len(train) + len(validation) + len(test) == 100
    assert abs(len(train) - 80) <= 2
    assert abs(len(validation) - 10) <= 2
    assert abs(len(test) - 10) <= 2
    assert set(train["id"]).isdisjoint(set(validation["id"]))
    assert set(train["id"]).isdisjoint(set(test["id"]))


def test_split_supervised_pool_large_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    # Use a smaller threshold in-test to keep the fixture light.
    import evaluations.common as common

    monkeypatch.setattr(common, "LARGE_POOL_THRESHOLD", 100)
    monkeypatch.setattr(common, "LARGE_TRAIN_SIZE", 80)
    monkeypatch.setattr(common, "LARGE_VAL_SIZE", 10)
    monkeypatch.setattr(common, "LARGE_TEST_SIZE", 10)

    frame = pd.DataFrame(
        {
            "id": [f"i{i}" for i in range(250)],
            "text": [f"text {i}" for i in range(250)],
            "target": ["a" if i % 2 == 0 else "b" for i in range(250)],
        }
    )
    train, validation, test = common.split_supervised_pool(frame, seed=0)
    assert len(train) == 80
    assert len(validation) == 10
    assert len(test) == 10


def test_chronological_split_order() -> None:
    frame = pd.DataFrame(
        {
            "id": [f"i{i}" for i in range(20)],
            "text": [f"text {i}" for i in range(20)],
            "target": ["x"] * 20,
            "date": pd.date_range("2020-01-01", periods=20, freq="D"),
        }
    )
    train, validation, test = split_supervised_pool(
        frame, chronological=True, date_column="date", stratify_column=None
    )
    assert train["date"].max() <= validation["date"].min()
    assert validation["date"].max() <= test["date"].min()


def test_write_supervised_parquets_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "evaluations.common.CACHE_ROOT",
        tmp_path / "cache",
    )
    cache_dir = task_cache_dir("toy_task")
    train = pd.DataFrame({"id": ["1"], "text": ["a"], "target": [0.0]})
    validation = pd.DataFrame({"id": ["2"], "text": ["b"], "target": [1.0]})
    test = pd.DataFrame({"id": ["3"], "text": ["c"], "target": [0.0]})
    paths = write_supervised_parquets(cache_dir, train, validation, test)
    assert paths["train"].exists()
    payload = {"task_id": "toy_task", "revision": None}
    out = tmp_path / "dataset.json"
    write_json(out, payload)
    assert json.loads(out.read_text())["task_id"] == "toy_task"


def test_download_prepared_dataset_fetches_recorded_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_json = tmp_path / "dataset.json"
    write_json(
        dataset_json,
        {
            "task_id": "toy_task",
            "repo_id": "org/toy",
            "revision": "abc123",
            "files": {"train": "train.parquet", "documents": "documents.parquet"},
        },
    )
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(kwargs)
        local_dir = Path(str(kwargs["local_dir"]))
        path = local_dir / str(kwargs["filename"])
        path.write_bytes(b"parquet")
        return str(path)

    hub = types.ModuleType("huggingface_hub")
    setattr(hub, "hf_hub_download", fake_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    cache_dir = tmp_path / "cache"
    paths = download_prepared_dataset(dataset_json, cache_dir=cache_dir)
    assert set(paths) == {"train", "documents"}
    assert paths["train"].read_bytes() == b"parquet"
    assert calls[0]["repo_id"] == "org/toy"
    assert calls[0]["revision"] == "abc123"
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["local_dir"] == cache_dir


def test_download_prepared_dataset_rejects_unpublished_record(tmp_path: Path) -> None:
    dataset_json = tmp_path / "dataset.json"
    write_json(
        dataset_json,
        {
            "task_id": "toy_task",
            "repo_id": "org/toy",
            "revision": None,
            "files": {"train": "train.parquet"},
        },
    )
    with pytest.raises(ValueError, match="no revision"):
        download_prepared_dataset(dataset_json)


def test_large_constants_match_plan() -> None:
    assert LARGE_POOL_THRESHOLD == 500_000
    assert LARGE_TRAIN_SIZE == 400_000
    assert LARGE_VAL_SIZE == 50_000
    assert LARGE_TEST_SIZE == 50_000


def test_deduplicate_supervised_pool_drops_conflicts_and_normalized_dupes() -> None:
    frame = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4", "5"],
            "text": ["Hello  World", "hello world", "Conflict", "CONFLICT ", "Unique"],
            "target": ["a", "a", "a", "b", "c"],
        }
    )
    cleaned = deduplicate_supervised_pool(frame, is_multilabel=False)
    assert cleaned["id"].tolist() == ["1", "5"]

    ml_frame = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "text": ["Same", "same ", "Clash", "clash"],
            "target": [["x", "y"], ["y", "x"], ["x"], ["y"]],
        }
    )
    ml_cleaned = deduplicate_supervised_pool(ml_frame, is_multilabel=True)
    assert ml_cleaned["id"].tolist() == ["1"]


def test_split_multilabel_stratified_balances_labels_and_is_deterministic() -> None:
    rows = []
    for i in range(100):
        labels = ["common"]
        if i % 5 == 0:
            labels.append("rare")
        if i % 2 == 0:
            labels.append("medium")
        rows.append({"id": f"r{i}", "text": f"doc {i}", "target": labels})
    frame = pd.DataFrame(rows)

    tr1, va1, te1 = split_multilabel_stratified(
        frame, fractions=(0.6, 0.2, 0.2), seed=42
    )
    tr2, va2, te2 = split_multilabel_stratified(
        frame, fractions=(0.6, 0.2, 0.2), seed=42
    )
    assert tr1["id"].tolist() == tr2["id"].tolist()
    assert va1["id"].tolist() == va2["id"].tolist()
    assert te1["id"].tolist() == te2["id"].tolist()

    assert len(tr1) + len(va1) + len(te1) == 100
    for split, expected_rare in ((tr1, 12), (va1, 4), (te1, 4)):
        rare_count = sum("rare" in ls for ls in split["target"])
        assert abs(rare_count - expected_rare) <= 1
