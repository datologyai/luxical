from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from luxical.builders import build_model_from_ngram_summary
from luxical.checkpoints import load_model
from luxical.ngrams import NgramSummary
from luxical.sparse_to_dense import EmbeddingTierSpec
from luxical.thermal import ThermalEmbeddingLayout, combine_thermal_bands
from projects.huggingface_integration.luxical_hf_wrapper import (
    LuxicalOneConfig,
    LuxicalOneModel,
    export_to_huggingface,
    load_from_huggingface,
)
from tests.testing_utils import create_test_arrow_tokenizer, create_test_model


def test_huggingface_export_matches_native_embedder(tmp_path) -> None:
    model = create_test_model()
    export_dir = export_to_huggingface(
        model,
        tmp_path / "hf_export",
    )
    assert (export_dir / "model.safetensors").exists()
    assert (export_dir / "tokenizer.json").exists()

    texts = [
        "luxical sparse runtime",
        "dense model",
        "luxical dense model runtime",
    ]
    native_output = model.batch_embed_texts(texts)

    model = AutoModel.from_pretrained(export_dir, trust_remote_code=True)
    model.eval()
    with torch.inference_mode():
        wrapper_output = model(texts).embeddings.cpu().numpy()

    np.testing.assert_allclose(wrapper_output, native_output, rtol=1e-5, atol=1e-6)


def test_native_loader_accepts_huggingface_export_directory(tmp_path) -> None:
    model = create_test_model()
    export_dir = export_to_huggingface(
        model,
        tmp_path / "hf_export",
    )
    loaded_model = load_model(export_dir)

    texts = [
        "luxical sparse runtime",
        "dense model",
    ]
    np.testing.assert_allclose(
        loaded_model.batch_embed_texts(texts),
        model.batch_embed_texts(texts),
        rtol=1e-5,
        atol=1e-6,
    )


def test_public_huggingface_loader_returns_native_model(tmp_path) -> None:
    model = create_test_model()
    export_dir = export_to_huggingface(
        model,
        tmp_path / "hf_export",
    )
    loaded_model = load_from_huggingface(export_dir)
    np.testing.assert_allclose(
        loaded_model.batch_embed_texts(["luxical sparse runtime"]),
        model.batch_embed_texts(["luxical sparse runtime"]),
        rtol=1e-5,
        atol=1e-6,
    )


def test_huggingface_export_preserves_thermal_layout_and_views(tmp_path: Path) -> None:
    layout = ThermalEmbeddingLayout((0.01, 0.1, 0.3), 3)
    model = replace(create_test_model(), thermal_layout=layout)
    export_dir = export_to_huggingface(model, tmp_path / "thermal_hf")
    wrapped = AutoModel.from_pretrained(export_dir, trust_remote_code=True)
    assert wrapped.config.thermal_temperatures == list(layout.temperatures)
    assert wrapped.thermal_layout == layout
    texts = ["luxical sparse runtime", "dense model"]
    with torch.inference_mode():
        embeddings = wrapped(texts).embeddings
    np.testing.assert_allclose(embeddings, model.batch_embed_texts(texts), atol=1e-6)
    torch.testing.assert_close(
        combine_thermal_bands(
            embeddings,
            wrapped.thermal_layout.num_bands,
            bands=[0, 2],
            weights=[1.0, 3.0],
        ),
        combine_thermal_bands(
            torch.from_numpy(model.batch_embed_texts(texts)),
            layout.num_bands,
            bands=[0, 2],
            weights=[1.0, 3.0],
        ),
    )
    assert load_from_huggingface(export_dir).thermal_layout == layout
    assert load_model(export_dir).thermal_layout == layout


def test_huggingface_export_records_tiered_v4_config_metadata(tmp_path: Path) -> None:
    ngrams = np.array([[1], [2], [3], [4], [5]], dtype=np.uint32)
    counts = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    summary = NgramSummary(
        ngrams=ngrams,
        approximate_counts=counts,
        total_ngrams_seen=150,
        hash_collisions_skipped=0,
    )
    tiers = (
        EmbeddingTierSpec(vocab_size=2, embedding_dim=8, num_shards=2),
        EmbeddingTierSpec(vocab_size=3, embedding_dim=4, num_shards=3),
    )
    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_tiers=tiers,
        mlp_dims=(16, 6),
        thermal_temperatures=(0.02, 0.2),
        dense_layer_init_seed=17,
    )
    export_dir = export_to_huggingface(model, tmp_path / "tiered_hf")
    wrapped = AutoModel.from_pretrained(export_dir, trust_remote_code=True)
    assert wrapped.config.vocab_size == 5
    assert wrapped.config.embedding_dim == 6
    assert wrapped.config.embedding_tiers == [[2, 8, 2], [3, 4, 3]]
    assert wrapped.config.thermal_temperatures == [0.02, 0.2]

    texts = ["luxical sparse runtime", "dense model", ""]
    with torch.inference_mode():
        actual = wrapped(texts).embeddings.cpu().numpy()
    np.testing.assert_allclose(
        actual, model.batch_embed_texts(texts), rtol=1e-5, atol=1e-6
    )
    reloaded = load_from_huggingface(export_dir)
    assert reloaded.dense_projector.embedding_tiers == tiers


def test_huggingface_wrapper_device_and_dtype_without_registered_params(
    tmp_path: Path,
) -> None:
    empty = LuxicalOneModel(LuxicalOneConfig())
    assert empty.device == torch.device("cpu")
    assert empty.dtype == torch.float32

    model = create_test_model()
    export_dir = export_to_huggingface(model, tmp_path / "hf_device_test")
    loaded = LuxicalOneModel.from_pretrained(export_dir)
    assert loaded.device == torch.device("cpu")
    assert loaded.dtype == torch.float32
    np.testing.assert_allclose(
        loaded(["luxical sparse runtime"]).embeddings.cpu().numpy(),
        model.batch_embed_texts(["luxical sparse runtime"]),
        rtol=1e-5,
        atol=1e-6,
    )


def test_huggingface_wrapper_supports_sequence_encoder_hybrid_v5_checkpoint(
    tmp_path: Path,
) -> None:
    from luxical import SequenceEncoderConfig

    ngrams = np.array(
        [
            [1, 2, 0xFFFFFFFF],
            [2, 3, 0xFFFFFFFF],
            [3, 0xFFFFFFFF, 0xFFFFFFFF],
            [2, 0xFFFFFFFF, 0xFFFFFFFF],
            [1, 0xFFFFFFFF, 0xFFFFFFFF],
        ],
        dtype=np.uint32,
    )
    counts = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    summary = NgramSummary(
        ngrams=ngrams,
        approximate_counts=counts,
        total_ngrams_seen=150,
        hash_collisions_skipped=0,
    )
    tiers = (
        EmbeddingTierSpec(vocab_size=2, embedding_dim=8, num_shards=1),
        EmbeddingTierSpec(vocab_size=3, embedding_dim=4, num_shards=1),
    )
    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_tiers=tiers,
        mlp_dims=(16, 6),
        dense_layer_init_seed=19,
        sequence_encoder_config=SequenceEncoderConfig(
            token_dim=8, state_dim=8, max_ngram_order=3, max_tokens=32
        ),
    )
    model.eval()
    model.build_sequence_lookup_table()
    export_dir = export_to_huggingface(model, tmp_path / "hybrid_hf")
    wrapped = AutoModel.from_pretrained(export_dir, trust_remote_code=True)
    texts = ["luxical sparse runtime", "runtime sparse luxical", ""]
    with torch.inference_mode():
        actual = wrapped(texts).embeddings.cpu().numpy()
    np.testing.assert_allclose(
        actual, model.batch_embed_texts(texts), rtol=1e-5, atol=1e-6
    )
    reloaded = load_from_huggingface(export_dir)
    assert reloaded.has_sequence_encoder
    assert reloaded.sequence_encoder is not None
