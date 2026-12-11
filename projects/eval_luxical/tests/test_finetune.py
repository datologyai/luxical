"""Joint Luxical and ReLU fine-tuning."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numba
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from numba.typed import Dict as NumbaTypedDict
from numpy.typing import NDArray

from embeval.finetune import (
    HEAD_CHECKPOINT_FILENAME,
    LARGE_FINETUNE_TRAIN_ROWS,
    FinetuneConfig,
    _rows_sharded,
    _slice_sharded,
    cache_tfidf,
    default_finetune_config,
    embed_cached_tfidf,
    finetune_binary_classification,
    finetune_multiclass_classification,
    finetune_multilabel_classification,
    load_binary_text_parquet,
    load_multilabel_text_parquet,
    save_finetuned_checkpoint,
)
from embeval.small_nn_modeling import TrainConfig, build_two_layer_relu
from embeval.tasks.binary_classification.eval import evaluate_binary_classification
from embeval.tasks.multiclass_classification.eval import (
    evaluate_multiclass_classification,
)
from embeval.tasks.multilabel_classification.eval import (
    evaluate_multilabel_classification,
)
from luxical.checkpoints import _dense_layers_as_numpy, load_model
from luxical.lexical_features import LexicalFeatureExtractor
from luxical.model import LuxicalEmbeddingModel
from luxical.ngrams import build_ngram_hash_to_idx_map
from luxical.sparse_to_dense import EmbeddingTierSpec, SparseToDenseNetwork
from luxical.thermal import ThermalEmbeddingLayout
from luxical.tokenization import ArrowTokenizer

_TOKENIZER_JSON = (
    '{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],'
    '"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,'
    '"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"luxical":1,'
    '"sparse":2,"dense":3,"runtime":4,"model":5},"unk_token":"[UNK]"}}'
)
_WORDS = ("luxical", "sparse", "dense", "runtime", "model")


def _texts(count: int, offset: int = 0) -> list[str]:
    return [
        f"{_WORDS[(index + offset) % 5]} {_WORDS[(index + offset + 1) % 5]}"
        for index in range(count)
    ]


def _tiny_embedder(
    *,
    output_dim: int,
    thermal: bool = False,
    hidden_dim: int | None = None,
    num_embedding_shards: int = 1,
    embedding_tiers: tuple[EmbeddingTierSpec, ...] | None = None,
) -> LuxicalEmbeddingModel:
    vocabulary_ngrams = np.array([[1], [2], [3], [4], [5]], dtype=np.uint32)
    ngram_index_by_hash = NumbaTypedDict.empty(numba.types.int64, numba.types.uint32)
    build_ngram_hash_to_idx_map(vocabulary_ngrams, ngram_index_by_hash)
    generator = np.random.default_rng(0)
    layout = ThermalEmbeddingLayout((0.1, 1.0), output_dim) if thermal else None
    if embedding_tiers is None:
        bag_width = output_dim if hidden_dim is None else hidden_dim
        if bag_width % num_embedding_shards != 0:
            raise ValueError("bag width must be divisible by num_embedding_shards")
        embedding_tiers = (
            EmbeddingTierSpec(
                vocab_size=5,
                embedding_dim=bag_width // num_embedding_shards,
                num_shards=num_embedding_shards,
            ),
        )
    d0 = sum(t.output_dim for t in embedding_tiers)
    dense_layers = [generator.normal(size=(output_dim, d0)).astype(np.float32)]
    tier_layers = [
        generator.normal(size=(t.embedding_dim, t.vocab_size)).astype(np.float32)
        for t in embedding_tiers
    ]
    projector = SparseToDenseNetwork(
        embedding_tiers=embedding_tiers,
        tier_layers=tier_layers,
        dense_layers=dense_layers,
    )
    return LuxicalEmbeddingModel(
        tokenizer=ArrowTokenizer(_TOKENIZER_JSON),
        lexical_feature_extractor=LexicalFeatureExtractor(
            vocabulary_ngrams=vocabulary_ngrams,
            ngram_index_by_hash=ngram_index_by_hash,
            idf_values=np.array([1.1, 0.9, 1.3, 1.0, 0.8], dtype=np.float32),
        ),
        dense_projector=projector,
        thermal_layout=layout,
    )


def _ngram_map(embedder: LuxicalEmbeddingModel) -> dict[int, int]:
    mapping = embedder.lexical_feature_extractor.ngram_index_by_hash
    return {int(key): int(mapping[key]) for key in mapping.keys()}


def _write_embedding_parquet(
    path: Path,
    embeddings: NDArray[np.float32],
    labels: NDArray[np.float32] | list[str] | list[list[str]],
    *,
    label_column: str,
) -> None:
    embedding_column = pa.FixedSizeListArray.from_arrays(
        pa.array(embeddings.reshape(-1), type=pa.float32()),
        embeddings.shape[1],
    )
    if label_column == "labels":
        label_array = pa.array(labels, type=pa.list_(pa.string()))
    elif isinstance(labels, list):
        label_array = pa.array(labels, type=pa.string())
    else:
        label_array = pa.array(labels, type=pa.float32())
    pq.write_table(
        pa.table({"embedding": embedding_column, label_column: label_array}),
        path,
    )


def _write_text_parquet(
    path: Path,
    texts: list[str],
    targets: NDArray[np.float32] | list[str] | list[list[str]],
) -> None:
    if isinstance(targets, np.ndarray):
        target_array = pa.array(targets, type=pa.float32())
    elif targets and isinstance(targets[0], list):
        target_array = pa.array(targets, type=pa.list_(pa.string()))
    else:
        target_array = pa.array(targets, type=pa.string())
    pq.write_table(
        pa.table(
            {
                "text": pa.array(texts, type=pa.string()),
                "target": target_array,
            }
        ),
        path,
    )


def _aggressive_config() -> FinetuneConfig:
    return FinetuneConfig(
        train=TrainConfig(num_epochs=2, optimizer_lr=1e-2, batch_size=2, seed=0),
        projector_lr=1e-2,
        bag_lr=1e-2,
    )


def test_finetune_trains_both_sides_and_reuses_tfidf(tmp_path: Path) -> None:
    embedder = _tiny_embedder(output_dim=4)
    train_texts = _texts(4)
    validation_texts = _texts(2, offset=1)
    test_texts = _texts(2, offset=2)
    train_labels = np.array([0, 1, 0, 1], dtype=np.float32)
    validation_labels = np.array([0, 1], dtype=np.float32)
    test_labels = np.array([1, 0], dtype=np.float32)
    frozen_embeddings = {
        "train": embedder.batch_embed_texts(train_texts),
        "validation": embedder.batch_embed_texts(validation_texts),
        "test": embedder.batch_embed_texts(test_texts),
    }
    for split_name, labels in (
        ("train", train_labels),
        ("validation", validation_labels),
        ("test", test_labels),
    ):
        _write_embedding_parquet(
            tmp_path / f"{split_name}_emb.parquet",
            frozen_embeddings[split_name],
            labels,
            label_column="label",
        )
    frozen = evaluate_binary_classification(
        train_embeddings=tmp_path / "train_emb.parquet",
        validation_embeddings=tmp_path / "validation_emb.parquet",
        test_embeddings=tmp_path / "test_emb.parquet",
        train_config=TrainConfig(num_epochs=1, optimizer_lr=1e-2, batch_size=1),
    )
    idf_before = embedder.lexical_feature_extractor.idf_values.copy()
    ngrams_before = embedder.lexical_feature_extractor.vocabulary_ngrams.copy()
    ngram_map_before = _ngram_map(embedder)
    projector_before = (
        embedder.dense_projector.embedding_bag.tier_weights[0].detach().clone()
    )
    fresh_head = build_two_layer_relu(None, input_dim=4, output_dim=1)
    calls = 0
    original = LexicalFeatureExtractor.transform

    def _count_transform(self, tokenized_documents):
        nonlocal calls
        calls += 1
        return original(self, tokenized_documents)

    with patch.object(LexicalFeatureExtractor, "transform", _count_transform):
        result = finetune_binary_classification(
            embedder=embedder,
            train_texts=train_texts,
            train_labels=train_labels,
            validation_texts=validation_texts,
            validation_labels=validation_labels,
            test_texts=test_texts,
            test_labels=test_labels,
            config=_aggressive_config(),
        )

    # Three splits, including the second epoch and the final scoring pass.
    assert calls == 3
    assert not torch.equal(
        projector_before,
        embedder.dense_projector.embedding_bag.tier_weights[0].detach(),
    )
    assert not torch.equal(
        fresh_head.layer1.weight, result.model.layer1.weight.detach().cpu()
    )
    np.testing.assert_array_equal(
        idf_before, embedder.lexical_feature_extractor.idf_values
    )
    np.testing.assert_array_equal(
        ngrams_before, embedder.lexical_feature_extractor.vocabulary_ngrams
    )
    assert ngram_map_before == _ngram_map(embedder)
    assert set(result.metrics_frame().columns) == set(frozen.metrics_frame().columns)

    save_dir = tmp_path / "checkpoint"
    save_finetuned_checkpoint(result.embedder, result.model, save_dir)
    loaded = load_model(save_dir)
    np.testing.assert_array_equal(
        _dense_layers_as_numpy(loaded.dense_projector)[0],
        _dense_layers_as_numpy(embedder.dense_projector)[0],
    )
    assert (save_dir / "model.safetensors").is_file()
    assert (save_dir / "tokenizer.json").is_file()
    assert (save_dir / HEAD_CHECKPOINT_FILENAME).is_file()

    text_parquet = tmp_path / "train_text.parquet"
    _write_text_parquet(text_parquet, train_texts, train_labels)
    reloaded_texts, reloaded_labels = load_binary_text_parquet(text_parquet)
    assert reloaded_texts == train_texts
    np.testing.assert_array_equal(reloaded_labels, train_labels)


def test_load_multilabel_text_parquet_rejects_empty_label(tmp_path: Path) -> None:
    path = tmp_path / "bad_multilabel.parquet"
    _write_text_parquet(path, ["luxical sparse"], [["alpha", ""]])
    with pytest.raises(ValueError, match="non-empty strings"):
        load_multilabel_text_parquet(path)


def test_multiclass_and_multilabel_metric_keys_match(tmp_path: Path) -> None:
    embedder = _tiny_embedder(output_dim=4)
    train_texts = _texts(4)
    validation_texts = _texts(2, offset=1)
    test_texts = _texts(2, offset=2)
    class_labels = (
        ["news", "sports", "news", "sports"],
        ["news", "sports"],
        ["sports", "news"],
    )
    multi_labels = (
        [["alpha"], ["alpha", "beta"], ["beta"], ["alpha"]],
        [["alpha"], ["beta"]],
        [["alpha", "beta"], ["alpha"]],
    )
    embeddings = [
        embedder.batch_embed_texts(train_texts),
        embedder.batch_embed_texts(validation_texts),
        embedder.batch_embed_texts(test_texts),
    ]
    splits = ("train", "validation", "test")
    for split_name, matrix, labels in zip(
        splits, embeddings, class_labels, strict=True
    ):
        _write_embedding_parquet(
            tmp_path / f"class_{split_name}.parquet",
            matrix,
            labels,
            label_column="label",
        )
    for split_name, matrix, labels in zip(
        splits, embeddings, multi_labels, strict=True
    ):
        _write_embedding_parquet(
            tmp_path / f"multi_{split_name}.parquet",
            matrix,
            labels,
            label_column="labels",
        )
    frozen_class = evaluate_multiclass_classification(
        train_embeddings=tmp_path / "class_train.parquet",
        validation_embeddings=tmp_path / "class_validation.parquet",
        test_embeddings=tmp_path / "class_test.parquet",
        train_config=TrainConfig(num_epochs=1, batch_size=1, optimizer_lr=1e-2),
    )
    frozen_multi = evaluate_multilabel_classification(
        train_embeddings=tmp_path / "multi_train.parquet",
        validation_embeddings=tmp_path / "multi_validation.parquet",
        test_embeddings=tmp_path / "multi_test.parquet",
        train_config=TrainConfig(num_epochs=1, batch_size=1, optimizer_lr=1e-2),
    )
    config = _aggressive_config()
    class_result = finetune_multiclass_classification(
        embedder=embedder,
        train_texts=train_texts,
        train_labels=class_labels[0],
        validation_texts=validation_texts,
        validation_labels=class_labels[1],
        test_texts=test_texts,
        test_labels=class_labels[2],
        config=config,
    )
    multi_result = finetune_multilabel_classification(
        embedder=embedder,
        train_texts=train_texts,
        train_labels=multi_labels[0],
        validation_texts=validation_texts,
        validation_labels=multi_labels[1],
        test_texts=test_texts,
        test_labels=multi_labels[2],
        config=config,
    )
    assert set(class_result.metrics_frame().columns) == set(
        frozen_class.metrics_frame().columns
    )
    assert set(multi_result.metrics_frame().columns) == set(
        frozen_multi.metrics_frame().columns
    )


def test_zero_bag_lr_trains_the_dense_tower_only() -> None:
    embedder = _tiny_embedder(output_dim=4, hidden_dim=3)
    bag_before = embedder.dense_projector.embedding_bag.tier_weights[0].detach().clone()
    dense_before = embedder.dense_projector.dense_layers[0].detach().clone()
    result = finetune_binary_classification(
        embedder=embedder,
        train_texts=_texts(4),
        train_labels=np.array([0, 1, 0, 1], dtype=np.float32),
        validation_texts=_texts(2, offset=1),
        validation_labels=np.array([0, 1], dtype=np.float32),
        test_texts=_texts(2, offset=2),
        test_labels=np.array([1, 0], dtype=np.float32),
        config=FinetuneConfig(
            train=TrainConfig(num_epochs=2, optimizer_lr=1e-2, batch_size=2, seed=0),
            projector_lr=1e-2,
            bag_lr=0.0,
        ),
    )
    assert torch.equal(
        bag_before, embedder.dense_projector.embedding_bag.tier_weights[0].detach()
    )
    assert not torch.equal(
        dense_before, embedder.dense_projector.dense_layers[0].detach()
    )
    assert result.evaluation.n_train == 4
    assert bool(embedder.dense_projector.embedding_bag.tier_weights[0].requires_grad)


def test_warm_start_requires_validation_split() -> None:
    embedder = _tiny_embedder(output_dim=4, hidden_dim=3)
    with pytest.raises(ValueError, match="warm_start requires a validation split"):
        finetune_binary_classification(
            embedder=embedder,
            train_texts=_texts(4),
            train_labels=np.array([0, 1, 0, 1], dtype=np.float32),
            test_texts=_texts(2, offset=2),
            test_labels=np.array([1, 0], dtype=np.float32),
            config=FinetuneConfig(
                train=TrainConfig(
                    num_epochs=1, optimizer_lr=1e-3, batch_size=2, seed=0
                ),
                warm_start=TrainConfig(
                    num_epochs=1, optimizer_lr=1e-2, batch_size=2, seed=0
                ),
            ),
        )


def test_warm_start_reverts_when_joint_validation_does_not_improve() -> None:
    embedder = _tiny_embedder(output_dim=4, hidden_dim=3)
    bag_before = embedder.dense_projector.embedding_bag.tier_weights[0].detach().clone()
    dense_before = embedder.dense_projector.dense_layers[0].detach().clone()
    scores = iter([0.8, 0.2])
    with patch(
        "embeval.finetune.binary_classification_gini",
        side_effect=lambda truth, pred: next(scores, 0.5),
    ):
        result = finetune_binary_classification(
            embedder=embedder,
            train_texts=_texts(4),
            train_labels=np.array([0, 1, 0, 1], dtype=np.float32),
            validation_texts=_texts(2, offset=1),
            validation_labels=np.array([0, 1], dtype=np.float32),
            test_texts=_texts(2, offset=2),
            test_labels=np.array([1, 0], dtype=np.float32),
            config=FinetuneConfig(
                train=TrainConfig(
                    num_epochs=3, optimizer_lr=1e-1, batch_size=2, seed=0
                ),
                projector_lr=1e-1,
                bag_lr=1e-1,
                warm_start=TrainConfig(
                    num_epochs=1, optimizer_lr=1e-2, batch_size=1, seed=0
                ),
            ),
        )
    # Revert restores the frozen projector and keeps the 1-epoch warm-start result.
    assert torch.equal(
        bag_before, embedder.dense_projector.embedding_bag.tier_weights[0].detach()
    )
    assert torch.equal(dense_before, embedder.dense_projector.dense_layers[0].detach())
    assert result.evaluation.epochs_trained == 1


def test_thermal_layout_still_updates_the_projector() -> None:
    embedder = _tiny_embedder(output_dim=4, thermal=True)
    before = embedder.dense_projector.embedding_bag.tier_weights[0].detach().clone()
    finetune_binary_classification(
        embedder=embedder,
        train_texts=_texts(4),
        train_labels=np.array([0, 1, 0, 1], dtype=np.float32),
        test_texts=_texts(2, offset=2),
        test_labels=np.array([1, 0], dtype=np.float32),
        config=_aggressive_config(),
    )
    assert not torch.equal(
        before, embedder.dense_projector.embedding_bag.tier_weights[0].detach()
    )


def test_sharded_row_batches_match_the_full_projection() -> None:
    for num_shards in (1, 2):
        embedder = _tiny_embedder(output_dim=4, num_embedding_shards=num_shards)
        features = cache_tfidf(embedder, _texts(6))
        full = embed_cached_tfidf(embedder, features, batch_size=6)
        by_row = embed_cached_tfidf(embedder, features, batch_size=1)
        np.testing.assert_allclose(by_row, full, rtol=1e-5, atol=1e-5)
        order = np.array([4, 1, 5, 0, 2], dtype=np.int64)
        gathered = (
            embedder.project_sparse_to_dense(_rows_sharded(features, order))
            .detach()
            .numpy()
        )
        np.testing.assert_allclose(gathered, full[order], rtol=1e-5, atol=1e-5)


def test_multi_shard_finetune_reuses_tfidf_and_updates_both_sides() -> None:
    embedder = _tiny_embedder(output_dim=4, hidden_dim=4, num_embedding_shards=2)
    assert embedder.dense_projector.embedding_tiers[0].num_shards == 2
    bag_before = embedder.dense_projector.embedding_bag.tier_weights[0].detach().clone()
    dense_before = embedder.dense_projector.dense_layers[0].detach().clone()
    calls = 0
    original = LexicalFeatureExtractor.transform

    def _count_transform(self, tokenized_documents):
        nonlocal calls
        calls += 1
        return original(self, tokenized_documents)

    with patch.object(LexicalFeatureExtractor, "transform", _count_transform):
        result = finetune_binary_classification(
            embedder=embedder,
            train_texts=_texts(4),
            train_labels=np.array([0, 1, 0, 1], dtype=np.float32),
            validation_texts=_texts(2, offset=1),
            validation_labels=np.array([0, 1], dtype=np.float32),
            test_texts=_texts(2, offset=2),
            test_labels=np.array([1, 0], dtype=np.float32),
            config=_aggressive_config(),
        )

    assert calls == 3
    assert not torch.equal(
        bag_before, embedder.dense_projector.embedding_bag.tier_weights[0].detach()
    )
    assert not torch.equal(
        dense_before, embedder.dense_projector.dense_layers[0].detach()
    )
    assert result.evaluation.n_train == 4
    assert result.evaluation.gini_score_validation is not None


def test_tiered_embedder_slice_gather_and_finetune() -> None:
    embedder = _tiny_embedder(
        output_dim=4,
        embedding_tiers=(EmbeddingTierSpec(2, 6, 2), EmbeddingTierSpec(3, 4, 2)),
    )
    texts = ["", *_texts(6)]
    features = cache_tfidf(embedder, texts)
    full = embedder.batch_embed_texts(texts)

    sliced = (
        embedder.project_sparse_to_dense(_slice_sharded(features, 1, 5))
        .detach()
        .numpy()
    )
    np.testing.assert_allclose(sliced, full[1:5], rtol=1e-5, atol=1e-5)

    order = np.array([5, 0, 3, 1, 6, 2], dtype=np.int64)
    gathered = (
        embedder.project_sparse_to_dense(_rows_sharded(features, order))
        .detach()
        .numpy()
    )
    np.testing.assert_allclose(gathered, full[order], rtol=1e-5, atol=1e-5)

    before = [
        t.detach().clone()
        for t in embedder.dense_projector.embedding_bag.tier_layers_logical()
    ]
    dense_before = embedder.dense_projector.dense_layers[0].detach().clone()
    result = finetune_binary_classification(
        embedder=embedder,
        train_texts=_texts(6),
        train_labels=np.array([0, 1, 0, 1, 0, 1], dtype=np.float32),
        validation_texts=_texts(4, offset=1),
        validation_labels=np.array([0, 1, 0, 1], dtype=np.float32),
        test_texts=_texts(4, offset=2),
        test_labels=np.array([1, 0, 1, 0], dtype=np.float32),
        config=_aggressive_config(),
    )
    after = embedder.dense_projector.embedding_bag.tier_layers_logical()
    assert all(
        not torch.equal(b, a.detach()) for b, a in zip(before, after, strict=True)
    )
    assert not torch.equal(
        dense_before, embedder.dense_projector.dense_layers[0].detach()
    )
    assert result.evaluation.n_train == 6


def test_default_finetune_config_scales_rates_and_batch_size_with_pool_size() -> None:
    large = default_finetune_config(LARGE_FINETUNE_TRAIN_ROWS)
    assert (large.bag_lr, large.projector_lr, large.train.optimizer_lr) == (
        1e-4,
        1e-4,
        1e-3,
    )
    assert large.train.batch_size == 4096
    assert large.warm_start is not None
    assert large.warm_start.batch_size == 4096

    medium = default_finetune_config(LARGE_FINETUNE_TRAIN_ROWS - 1)
    assert (medium.bag_lr, medium.projector_lr, medium.train.optimizer_lr) == (
        1e-5,
        1e-5,
        3e-4,
    )
    assert medium.train.batch_size == 1024

    tiny = default_finetune_config(512)
    assert tiny.train.batch_size == 128
    assert tiny.bag_lr == 1e-5


def test_seed_drives_head_initialization_even_with_full_batch(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    train_emb = rng.normal(size=(16, 8)).astype(np.float32)
    val_emb = rng.normal(size=(8, 8)).astype(np.float32)
    test_emb = rng.normal(size=(8, 8)).astype(np.float32)

    train_pq = tmp_path / "mc_train.parquet"
    val_pq = tmp_path / "mc_val.parquet"
    test_pq = tmp_path / "mc_test.parquet"
    _write_embedding_parquet(
        train_pq,
        train_emb,
        ["a" if i % 2 == 0 else "b" for i in range(16)],
        label_column="label",
    )
    _write_embedding_parquet(
        val_pq,
        val_emb,
        ["a" if i % 2 == 0 else "b" for i in range(8)],
        label_column="label",
    )
    _write_embedding_parquet(
        test_pq,
        test_emb,
        ["a" if i % 2 == 0 else "b" for i in range(8)],
        label_column="label",
    )

    cfg_seed0 = TrainConfig(num_epochs=3, optimizer_lr=1e-2, batch_size=4, seed=0)
    cfg_seed1 = TrainConfig(num_epochs=3, optimizer_lr=1e-2, batch_size=4, seed=1)
    res0_a = evaluate_multiclass_classification(
        train_embeddings=train_pq,
        validation_embeddings=val_pq,
        test_embeddings=test_pq,
        train_config=cfg_seed0,
    )
    res0_b = evaluate_multiclass_classification(
        train_embeddings=train_pq,
        validation_embeddings=val_pq,
        test_embeddings=test_pq,
        train_config=cfg_seed0,
    )
    res1 = evaluate_multiclass_classification(
        train_embeddings=train_pq,
        validation_embeddings=val_pq,
        test_embeddings=test_pq,
        train_config=cfg_seed1,
    )
    assert res0_a.model.config.init_seed == 0
    assert res1.model.config.init_seed == 1
    assert torch.equal(res0_a.model.layer1.weight, res0_b.model.layer1.weight)
    assert not torch.equal(res0_a.model.layer1.weight, res1.model.layer1.weight)

    # Finetune default head init_seed also follows the config seed.
    ft0 = finetune_multiclass_classification(
        embedder=_tiny_embedder(output_dim=4),
        train_texts=_texts(6),
        train_labels=["a", "b", "a", "b", "a", "b"],
        validation_texts=_texts(4, offset=1),
        validation_labels=["a", "b", "a", "b"],
        test_texts=_texts(4, offset=2),
        test_labels=["b", "a", "b", "a"],
        config=default_finetune_config(6, seed=0),
    )
    ft2 = finetune_multiclass_classification(
        embedder=_tiny_embedder(output_dim=4),
        train_texts=_texts(6),
        train_labels=["a", "b", "a", "b", "a", "b"],
        validation_texts=_texts(4, offset=1),
        validation_labels=["a", "b", "a", "b"],
        test_texts=_texts(4, offset=2),
        test_labels=["b", "a", "b", "a"],
        config=default_finetune_config(6, seed=2),
    )
    assert ft0.model.config.init_seed == 0
    assert ft2.model.config.init_seed == 2
    assert not torch.equal(ft0.model.layer1.weight, ft2.model.layer1.weight)
