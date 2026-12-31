from __future__ import annotations

import uuid

import numba
import numpy as np
import pytest
from numba.typed import Dict as NumbaTypedDict

from luxical.builders import (
    DEFAULT_EMBEDDING_INIT_NORM,
    VocabularySelectionConfig,
    build_model_from_ngram_summary,
    fit_tiers_to_vocab_size,
    initialize_dense_network,
    octave_embedding_tiers,
)
from luxical.checkpoints import (
    LEGACY_MODEL_FORMAT_VERSION,
    LUXICAL_TWO_MODEL_FORMAT_VERSION,
    load_model,
    model_from_weight_state_dict,
    model_to_tensor_state_dict,
    pack_integer_dict,
    save_checkpoint_snapshot,
    save_model,
    snapshot_model,
    unpack_integer_dict,
)
from luxical.lexical_features import _fast_tfidf_transform
from luxical.ngrams import NgramSummary
from luxical.sparse_to_dense import EmbeddingTierSpec
from tests.testing_utils import (
    assert_same_model_state,
    create_test_arrow_tokenizer,
    create_test_model,
    write_legacy_npz_fixture,
)


def test_numba_dict_serialization() -> None:
    d = NumbaTypedDict.empty(numba.types.int64, numba.types.uint32)
    d[12345] = np.uint32(100)
    d[67890] = np.uint32(200)
    d[123] = np.uint32(50)
    keys, values = unpack_integer_dict(d)
    reconstructed_d = pack_integer_dict(keys, values)
    assert reconstructed_d == d


def test_tfidf_computation() -> None:
    bow_data = np.array([2, 1, 1, 3], dtype=np.int32)
    bow_indices = np.array([0, 2, 0, 1], dtype=np.int32)
    bow_indptr = np.array([0, 2, 4], dtype=np.int32)
    idf_values = np.array([0.5, 1.0, 2.0], dtype=np.float32)

    tfidf_data = np.empty_like(bow_data, dtype=np.float32)
    _fast_tfidf_transform(
        bow_data=bow_data,
        bow_indices=bow_indices,
        bow_indptr=bow_indptr,
        idf_values=idf_values,
        tfidf_data=tfidf_data,
        l2_normalize=True,
    )

    expected_doc1 = np.array([1.0, 2.0]) / np.linalg.norm([1.0, 2.0])
    np.testing.assert_allclose(tfidf_data[:2], expected_doc1, rtol=1e-5)


def test_shared_tensor_state_dict_roundtrip() -> None:
    model = create_test_model()
    roundtripped = model_from_weight_state_dict(
        model.tokenizer,
        model_to_tensor_state_dict(model),
    )
    assert_same_model_state(model, roundtripped)


def test_model_save_load_roundtrip_safetensors_directory(tmp_path) -> None:
    model = create_test_model()
    checkpoint_dir = tmp_path / "luxical_model_dir_explicit"
    save_model(model, checkpoint_dir)
    assert (checkpoint_dir / "tokenizer.json").is_file()
    assert (checkpoint_dir / "model.safetensors").is_file()
    loaded_model = load_model(checkpoint_dir)
    assert_same_model_state(model, loaded_model)
    texts = ["luxical sparse runtime", "dense model"]
    np.testing.assert_allclose(
        loaded_model.batch_embed_texts(texts),
        model.batch_embed_texts(texts),
        rtol=1e-5,
        atol=1e-6,
    )


def test_model_save_load_roundtrip_fsspec_memory_uri() -> None:
    model = create_test_model()
    uri = f"memory://luxical-ckpt-{uuid.uuid4().hex}"
    save_model(model, uri)
    loaded_model = load_model(uri)
    assert_same_model_state(model, loaded_model)
    texts = ["luxical sparse runtime", "dense model"]
    np.testing.assert_allclose(
        loaded_model.batch_embed_texts(texts),
        model.batch_embed_texts(texts),
        rtol=1e-5,
        atol=1e-6,
    )


def test_legacy_npz_roundtrip_fsspec_memory_uri() -> None:
    model = create_test_model(legacy_embedding_relu=True)
    uri = f"memory://luxical-legacy-{uuid.uuid4().hex}.npz"
    write_legacy_npz_fixture(model, uri)
    loaded_model = load_model(uri)
    assert_same_model_state(model, loaded_model)
    texts = ["luxical sparse runtime", "dense model"]
    np.testing.assert_allclose(
        loaded_model.batch_embed_texts(texts),
        model.batch_embed_texts(texts),
        rtol=1e-5,
        atol=1e-6,
    )


def test_model_load_requires_tokenizer_sidecar(tmp_path) -> None:
    from safetensors.torch import save_file

    model = create_test_model()
    incomplete = tmp_path / "incomplete_ckpt"
    incomplete.mkdir()
    save_file(
        model_to_tensor_state_dict(model),
        str(incomplete / "model.safetensors"),
    )
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        load_model(incomplete)


def test_save_model_rejects_safetensors_file_path(tmp_path) -> None:
    model = create_test_model()
    bad = tmp_path / "out.safetensors"
    with pytest.raises(ValueError, match="checkpoint directory"):
        save_model(model, bad)


def test_load_model_rejects_safetensors_file_path(tmp_path) -> None:
    model = create_test_model()
    ckpt = tmp_path / "ckpt"
    save_model(model, ckpt)
    weights_file = ckpt / "model.safetensors"
    with pytest.raises(ValueError, match="directory"):
        load_model(weights_file)


def test_model_loads_legacy_npz_checkpoint(tmp_path) -> None:
    model = create_test_model(legacy_embedding_relu=True)
    legacy_path = tmp_path / "legacy_model.npz"
    write_legacy_npz_fixture(model, legacy_path)
    loaded_model = load_model(legacy_path)
    assert_same_model_state(model, loaded_model)
    texts = ["luxical sparse runtime", "dense model"]
    np.testing.assert_allclose(
        loaded_model.batch_embed_texts(texts),
        model.batch_embed_texts(texts),
        rtol=1e-5,
        atol=1e-6,
    )


def test_model_version_checking_for_legacy_npz(tmp_path) -> None:
    model = create_test_model()
    legacy_path = tmp_path / "legacy_model.npz"
    bad_path = tmp_path / "bad_model.npz"
    write_legacy_npz_fixture(model, legacy_path)

    with np.load(legacy_path) as npzfile:
        saved_version = npzfile["version"].item()
        assert saved_version == LEGACY_MODEL_FORMAT_VERSION
        bad_data = dict(npzfile.items())
    bad_data["version"] = np.array([999], dtype=np.int64)
    np.savez(bad_path, **bad_data)

    with pytest.raises(NotImplementedError, match="999"):
        load_model(bad_path)


def test_initialize_model_from_ngram_summary() -> None:
    ngrams = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.uint32)
    counts = np.array([10, 25, 50, 100], dtype=np.int64)
    summary = NgramSummary(
        ngrams=ngrams,
        approximate_counts=counts,
        total_ngrams_seen=200,
        hash_collisions_skipped=1,
    )

    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_dim=5,
        mlp_dims=[4],
        vocab_selection_config=VocabularySelectionConfig(
            min_ngram_count=20, max_vocab_size=10
        ),
        dense_layer_init_seed=42,
    )

    assert model.lexical_feature_extractor.vocabulary_ngrams.shape[0] == 3
    assert model.lexical_feature_extractor.idf_values.shape[0] == 3
    assert len(model.lexical_feature_extractor.ngram_index_by_hash) == 3
    assert model.dense_projector.embedding_bag.tier_weights[0].T.shape == (5, 3)
    assert model.dense_projector.dense_layers[0].shape == (4, 5)
    assert np.all(model.lexical_feature_extractor.idf_values > 0)
    assert np.all(np.isfinite(model.lexical_feature_extractor.idf_values))
    assert (
        model.lexical_feature_extractor.idf_values[0]
        > model.lexical_feature_extractor.idf_values[-1]
    )


def test_initialize_model_from_ngram_summary_without_idf_scaling() -> None:
    ngrams = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.uint32)
    counts = np.array([10, 25, 50, 100], dtype=np.int64)
    summary = NgramSummary(
        ngrams=ngrams,
        approximate_counts=counts,
        total_ngrams_seen=200,
        hash_collisions_skipped=1,
    )

    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_dim=5,
        mlp_dims=[4],
        vocab_selection_config=VocabularySelectionConfig(
            min_ngram_count=20, max_vocab_size=10
        ),
        dense_layer_init_seed=42,
        use_idf_scaling=False,
    )

    assert model.lexical_feature_extractor.idf_values.shape[0] == 3
    assert np.allclose(model.lexical_feature_extractor.idf_values, 1.0)


def test_embed_texts_runs_end_to_end() -> None:
    model = create_test_model()
    texts = ["luxical sparse runtime", "dense model"]
    out = model.batch_embed_texts(texts)
    assert out.shape == (2, model.dense_projector.output_dim)


def test_sharded_model_build_and_checkpoint_roundtrip(tmp_path) -> None:
    ngrams = np.array([[1], [2], [3], [4], [5]], dtype=np.uint32)
    counts = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    summary = NgramSummary(
        ngrams=ngrams,
        approximate_counts=counts,
        total_ngrams_seen=150,
        hash_collisions_skipped=0,
    )
    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_dim=4,
        num_embedding_shards=3,
        mlp_dims=[8, 4],
        dense_layer_init_seed=7,
    )
    assert model.dense_projector.embedding_tiers == (
        EmbeddingTierSpec(vocab_size=5, embedding_dim=4, num_shards=3),
    )
    assert model.dense_projector.embedding_bag.tier_weights[0].shape == (5, 4)
    assert model.dense_projector.dense_layers[0].shape == (8, 12)

    ckpt_dir = tmp_path / "sharded_ckpt"
    save_model(model, ckpt_dir)
    loaded = load_model(ckpt_dir)
    assert_same_model_state(model, loaded)

    texts = ["luxical sparse runtime", "dense model", ""]
    np.testing.assert_allclose(
        loaded.batch_embed_texts(texts),
        model.batch_embed_texts(texts),
        rtol=1e-5,
        atol=1e-6,
    )

    # Intermediate format versions between v1 and v4 are intentionally unsupported.
    import torch

    v4_state = model_to_tensor_state_dict(model)
    for unsupported_version in (2, 3):
        bad_state = dict(v4_state)
        bad_state["embedder.version"] = torch.tensor(
            [unsupported_version], dtype=torch.int64
        )
        with pytest.raises(NotImplementedError, match="Unsupported model version"):
            model_from_weight_state_dict(model.tokenizer, bad_state)


def test_tiered_model_v4_roundtrip_init_and_vocab_fitting(tmp_path) -> None:
    ngrams = np.array([[i] for i in range(1, 11)], dtype=np.uint32)
    counts = np.arange(1, 11, dtype=np.int64) * 10
    summary = NgramSummary(
        ngrams=ngrams,
        approximate_counts=counts,
        total_ngrams_seen=int(counts.sum()),
        hash_collisions_skipped=0,
    )
    base_tiers = (
        EmbeddingTierSpec(vocab_size=3, embedding_dim=12, num_shards=2),  # 24d
        EmbeddingTierSpec(vocab_size=3, embedding_dim=8, num_shards=2),  # 16d
        EmbeddingTierSpec(vocab_size=4, embedding_dim=4, num_shards=3),  # 12d
    )
    # min_ngram_count=60 keeps 5 ngrams -> drops tail tier and shrinks tier 1 to vocab_size=2.
    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        vocab_selection_config=VocabularySelectionConfig(
            min_ngram_count=60, max_vocab_size=10
        ),
        embedding_tiers=base_tiers,
        mlp_dims=(16, 6),
        thermal_temperatures=(0.02, 0.05, 0.2),
        dense_layer_init_seed=11,
    )
    assert model.dense_projector.embedding_tiers == (
        EmbeddingTierSpec(vocab_size=3, embedding_dim=12, num_shards=2),
        EmbeddingTierSpec(vocab_size=2, embedding_dim=8, num_shards=2),
    )
    assert model.dense_projector.mlp_dims == (16, 6)
    assert model.dense_projector.dense_layers[0].shape == (16, 40)
    state = model_to_tensor_state_dict(model)
    assert int(state["embedder.version"].item()) == LUXICAL_TWO_MODEL_FORMAT_VERSION
    assert "embedder.embedding_tier_specs" in state
    assert "embedder.embedding_tier_weight_0" in state

    for ckpt_target in (
        tmp_path / "tiered_v4",
        f"memory://luxical-tiered-{uuid.uuid4().hex}",
    ):
        save_model(model, ckpt_target)
        loaded = load_model(ckpt_target)
        assert_same_model_state(model, loaded)
        texts = ["luxical sparse runtime", "dense model", ""]
        np.testing.assert_allclose(
            loaded.batch_embed_texts(texts),
            model.batch_embed_texts(texts),
            rtol=1e-5,
            atol=1e-6,
        )

    assert octave_embedding_tiers(3_000_000) == (
        EmbeddingTierSpec(32_000, 480, 1),
        EmbeddingTierSpec(32_000, 400, 1),
        EmbeddingTierSpec(64_000, 320, 1),
        EmbeddingTierSpec(128_000, 272, 1),
        EmbeddingTierSpec(256_000, 224, 1),
        EmbeddingTierSpec(512_000, 176, 1),
        EmbeddingTierSpec(1_024_000, 144, 1),
        EmbeddingTierSpec(952_000, 112, 1),
    )
    assert octave_embedding_tiers(
        2_000_000,
        head_vocab_size=256_000,
        head_dim=192,
        head_shards=6,
        step_dim=32,
        min_dim=64,
        target_octave_output_dim=384,
    ) == (
        EmbeddingTierSpec(256_000, 192, 6),
        EmbeddingTierSpec(256_000, 160, 2),
        EmbeddingTierSpec(512_000, 128, 3),
        EmbeddingTierSpec(976_000, 96, 4),
    )
    with pytest.raises(ValueError, match="exceeds"):
        fit_tiers_to_vocab_size(base_tiers, 11)

    # Collapsing to 1 tier produces a 1-element embedding_tiers tuple.
    single_model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        vocab_selection_config=VocabularySelectionConfig(
            min_ngram_count=90, max_vocab_size=10
        ),
        embedding_tiers=base_tiers,
        mlp_dims=(16, 8),
    )
    assert single_model.dense_projector.embedding_tiers == (
        EmbeddingTierSpec(vocab_size=2, embedding_dim=12, num_shards=2),
    )

    # Verify variance-balanced equal-norm initialization across disparate (v_t, d_t).
    stat_tiers = (EmbeddingTierSpec(4096, 256, 2), EmbeddingTierSpec(16384, 64, 4))
    net = initialize_dense_network(
        input_dim=20480,
        mlp_dims=[128, 64],
        embedding_tiers=stat_tiers,
        seed=99,
    )
    for tier_layer in net.embedding_bag.tier_layers_logical():
        assert float(tier_layer.pow(2).sum(dim=0).mean().item()) == pytest.approx(
            DEFAULT_EMBEDDING_INIT_NORM**2, rel=0.03
        )


def test_snapshot_model_isolates_weights_from_mutations(tmp_path) -> None:
    import torch

    model = create_test_model()
    texts = ["luxical sparse runtime", "dense model"]
    before = model.batch_embed_texts(texts)
    snap = snapshot_model(model)
    with torch.no_grad():
        model.dense_projector.embedding_bag.tier_weights[0].add_(5.0)
    save_checkpoint_snapshot(snap, tmp_path / "snap")
    np.testing.assert_allclose(
        load_model(tmp_path / "snap").batch_embed_texts(texts),
        before,
        rtol=1e-5,
        atol=1e-6,
    )


def test_model_convenience_properties_and_methods() -> None:
    import pyarrow as pa
    import torch

    model = create_test_model()
    assert model.embedding_dim == model.dense_projector.output_dim
    assert (
        model.vocab_size == model.lexical_feature_extractor.vocabulary_ngrams.shape[0]
    )
    assert model.max_ngram_length == model.lexical_feature_extractor.max_ngram_length
    assert model.device == torch.device("cpu")

    assert model.eval() is model
    assert not model.dense_projector.training
    assert model.train() is model
    assert model.dense_projector.training
    assert model.to("cpu") is model

    texts = ["luxical sparse runtime", "dense model"]
    from_list = model.batch_embed_texts(texts)
    from_arrow = model.batch_embed_texts(pa.array(texts, type=pa.string()))
    np.testing.assert_allclose(from_arrow, from_list, rtol=1e-6, atol=1e-6)


def test_select_vocabulary_raises_when_no_ngrams_meet_threshold() -> None:
    from luxical.builders import select_vocabulary_from_ngram_summary

    summary = NgramSummary(
        ngrams=np.array([[1, 0], [2, 0]], dtype=np.uint32),
        approximate_counts=np.array([1, 2], dtype=np.int64),
        total_ngrams_seen=3,
        hash_collisions_skipped=0,
    )
    with pytest.raises(ValueError, match="No ngrams met min_ngram_count"):
        select_vocabulary_from_ngram_summary(
            ngram_summary=summary,
            config=VocabularySelectionConfig(min_ngram_count=10, max_vocab_size=10),
        )


def test_oov_and_empty_texts_produce_unit_norm_embeddings() -> None:
    model = create_test_model()
    embeddings = model.batch_embed_texts(["", "completely_oov_token", "luxical"])
    assert np.isfinite(embeddings).all()
    np.testing.assert_allclose(
        np.linalg.norm(embeddings, axis=1), np.ones(3), atol=1e-6
    )
    np.testing.assert_allclose(embeddings[0], embeddings[1], atol=1e-6)
