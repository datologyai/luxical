from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from luxical.builders import build_model_from_ngram_summary
from luxical.checkpoints import (
    LEGACY_MODEL_FORMAT_VERSION,
    LUXICAL_TWO_MODEL_FORMAT_VERSION,
    load_model,
    model_from_weight_state_dict,
    model_to_tensor_state_dict,
    save_model,
)
from luxical.ngrams import NgramSummary
from luxical.thermal import ThermalEmbeddingLayout, combine_thermal_bands
from tests.testing_utils import assert_same_model_state, create_test_model


@pytest.mark.parametrize(
    "temperatures", [(), (0.0,), (-0.1,), (float("nan"),), (float("inf"),)]
)
def test_layout_rejects_nonpositive_or_nonfinite_temperatures(
    temperatures: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="temperatures"):
        ThermalEmbeddingLayout(temperatures, 4)


@pytest.mark.parametrize("dimension", [0, -2, 3])
def test_layout_requires_equal_positive_band_dimensions(dimension: int) -> None:
    with pytest.raises(ValueError, match="dimension"):
        ThermalEmbeddingLayout((0.01, 0.1), dimension)


def test_combined_similarity_is_weighted_band_cosine() -> None:
    layout = ThermalEmbeddingLayout((0.01, 0.1), 4)
    embeddings = torch.tensor([[3.0, 4.0, 30.0, 0.0], [0.0, 2.0, 0.0, 0.5]])
    combined = combine_thermal_bands(
        embeddings, layout.num_bands, bands=[1, 0], weights=[3.0, 1.0]
    )
    torch.testing.assert_close(
        combined,
        torch.tensor(
            [[math.sqrt(0.75), 0.0, 0.3, 0.4], [0.0, math.sqrt(0.75), 0.0, 0.5]]
        ),
    )
    # Band 1 has cosine 0 and band 0 has cosine 0.8, independent of raw norms.
    assert float(combined[0] @ combined[1]) == pytest.approx(0.2)
    scaled = embeddings * torch.tensor([10.0, 10.0, 0.01, 0.01])
    scaled_combined = combine_thermal_bands(
        scaled, layout.num_bands, bands=[1, 0], weights=[3.0, 1.0]
    )
    torch.testing.assert_close(combined, scaled_combined)
    torch.testing.assert_close(
        torch.linalg.vector_norm(combined, dim=-1), torch.ones(2)
    )


def test_equal_weight_view_is_mean_band_cosine_and_preserves_gradients() -> None:
    layout = ThermalEmbeddingLayout((0.01, 0.1), 4)
    embeddings = torch.tensor(
        [[3.0, 4.0, 30.0, 0.0], [0.0, 2.0, 0.0, 0.5]], requires_grad=True
    )
    combined = combine_thermal_bands(embeddings, layout.num_bands)
    cosine = combined[0] @ combined[1]
    assert cosine.item() == pytest.approx(0.4)
    cosine.backward()
    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()
    assert torch.count_nonzero(embeddings.grad[:, :2]) > 0
    assert torch.count_nonzero(embeddings.grad[:, 2:]) > 0


def test_combination_selects_subset_and_broadcasts_across_batches() -> None:
    embeddings = torch.tensor(
        [[[3.0, 4.0, 20.0, 0.0, 0.0, 2.0]], [[0.0, 2.0, 1.0, 0.0, 4.0, 3.0]]]
    )
    combined = combine_thermal_bands(embeddings, 3, bands=[2, 0], weights=[1.0, 3.0])
    expected = torch.tensor(
        [
            [[0.0, 0.5, 0.6 * math.sqrt(0.75), 0.8 * math.sqrt(0.75)]],
            [[0.4, 0.3, 0.0, math.sqrt(0.75)]],
        ]
    )
    torch.testing.assert_close(combined, expected)


def test_band_access_and_zero_vectors() -> None:
    layout = ThermalEmbeddingLayout((0.01, 0.1), 4)
    embeddings = torch.tensor([[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    uniform_band = 1.0 / math.sqrt(2)
    torch.testing.assert_close(
        layout.band_embeddings(embeddings, 0),
        torch.tensor([[0.6, 0.8], [uniform_band, uniform_band]]),
    )
    torch.testing.assert_close(
        layout.band_embeddings(embeddings, 0, normalize=False), embeddings[:, :2]
    )
    combined = combine_thermal_bands(embeddings, layout.num_bands)
    torch.testing.assert_close(
        combined,
        torch.tensor(
            [
                [0.6, 0.8, uniform_band, uniform_band],
                [uniform_band, uniform_band, uniform_band, uniform_band],
            ]
        )
        / math.sqrt(2),
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(combined, dim=-1), torch.ones(2)
    )


@pytest.mark.parametrize(
    "bands,weights",
    [
        ([], None),
        ([0], []),
        ([0], [-1.0]),
        ([0], [0.0]),
        ([0], [float("nan")]),
        ([0], [float("inf")]),
    ],
)
def test_invalid_weights_or_empty_selection_are_rejected(
    bands: list[int], weights: list[float] | None
) -> None:
    with pytest.raises(ValueError):
        combine_thermal_bands(torch.ones(2, 4), 2, bands=bands, weights=weights)


def test_accessors_reject_wrong_dimensions_and_indices() -> None:
    layout = ThermalEmbeddingLayout((0.01, 0.1), 4)
    with pytest.raises(ValueError, match="dimension"):
        layout.band_embeddings(torch.ones(2, 6), 0)
    with pytest.raises(IndexError):
        combine_thermal_bands(torch.ones(2, 4), layout.num_bands, bands=[2])


def test_model_emits_equal_weight_bands() -> None:
    layout = ThermalEmbeddingLayout((0.01, 0.1, 0.5), 3)
    model = replace(create_test_model(), thermal_layout=layout)
    texts = ["luxical sparse runtime", "dense model"]
    features = model.shard_lexical_features(
        model.lexical_featurize(model.tokenize(texts))
    )
    raw = model.dense_projector(features)
    output = model.project_sparse_to_dense(features)
    torch.testing.assert_close(output, combine_thermal_bands(raw, layout.num_bands))
    for band in layout.split(output, normalize=False):
        torch.testing.assert_close(
            torch.linalg.vector_norm(band, dim=-1), torch.full((2,), 1 / math.sqrt(3))
        )
    np.testing.assert_allclose(
        model.batch_embed_texts(texts), output.detach().numpy(), atol=1e-6
    )
    with pytest.raises(ValueError, match="dimension"):
        replace(model, thermal_layout=ThermalEmbeddingLayout((0.01, 0.1), 4))


def test_builder_attaches_thermal_layout() -> None:
    plain = create_test_model()
    summary = NgramSummary(
        ngrams=plain.lexical_feature_extractor.vocabulary_ngrams,
        approximate_counts=np.arange(1, 6, dtype=np.int64),
        total_ngrams_seen=15,
        hash_collisions_skipped=0,
    )
    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=plain.tokenizer,
        embedding_dim=4,
        mlp_dims=[6],
        thermal_temperatures=(0.01, 0.1),
    )
    assert model.thermal_layout == ThermalEmbeddingLayout((0.01, 0.1), 6)


@pytest.mark.parametrize("format_name", ["state_dict", "safetensors", "memory"])
def test_thermal_checkpoint_roundtrip_preserves_layout_and_embeddings(
    tmp_path: Path, format_name: str
) -> None:
    model = replace(
        create_test_model(), thermal_layout=ThermalEmbeddingLayout((0.01, 0.1, 0.3), 3)
    )
    state = model_to_tensor_state_dict(model)
    assert state["embedder.version"].item() == LUXICAL_TWO_MODEL_FORMAT_VERSION
    if format_name == "state_dict":
        loaded = model_from_weight_state_dict(model.tokenizer, state)
    else:
        path = (
            f"memory://thermal-{tmp_path.name}"
            if format_name == "memory"
            else tmp_path / "thermal"
        )
        save_model(model, path)
        loaded = load_model(path)
    assert_same_model_state(model, loaded)
    texts = ["luxical sparse runtime", "dense model"]
    np.testing.assert_allclose(
        loaded.batch_embed_texts(texts), model.batch_embed_texts(texts), atol=1e-6
    )


def test_plain_checkpoint_uses_current_version_and_has_no_layout() -> None:
    model = create_test_model()
    state = model_to_tensor_state_dict(model)
    assert state["embedder.version"].item() == LUXICAL_TWO_MODEL_FORMAT_VERSION
    assert "embedder.thermal_temperatures" not in state
    assert model_from_weight_state_dict(model.tokenizer, state).thermal_layout is None


def test_version_one_checkpoint_roundtrips_without_thermal_layout() -> None:
    model = create_test_model(legacy_embedding_relu=True)
    state = model_to_tensor_state_dict(model)
    assert state["embedder.version"].item() == LEGACY_MODEL_FORMAT_VERSION
    loaded = model_from_weight_state_dict(model.tokenizer, state)
    assert_same_model_state(model, loaded)
    assert (
        model_to_tensor_state_dict(loaded)["embedder.version"].item()
        == LEGACY_MODEL_FORMAT_VERSION
    )


def test_legacy_v1_rejects_thermal_layout() -> None:
    model = replace(
        create_test_model(legacy_embedding_relu=True),
        thermal_layout=ThermalEmbeddingLayout((0.02, 0.05, 0.2), 3),
    )
    with pytest.raises(ValueError, match="Legacy v1 checkpoints do not support"):
        model_to_tensor_state_dict(model)


def test_thermal_checkpoint_rejects_multidimensional_metadata() -> None:
    model = create_test_model()
    state = model_to_tensor_state_dict(model)
    state["embedder.thermal_temperatures"] = torch.tensor([[0.01, 0.1, 0.3]])
    with pytest.raises(ValueError, match="one-dimensional"):
        model_from_weight_state_dict(model.tokenizer, state)
    legacy_model = create_test_model(legacy_embedding_relu=True)
    legacy_state = model_to_tensor_state_dict(legacy_model)
    legacy_state["embedder.thermal_temperatures"] = torch.tensor([[0.01, 0.1, 0.3]])
    legacy_state["embedder.version"] = torch.tensor([LEGACY_MODEL_FORMAT_VERSION])
    assert (
        model_from_weight_state_dict(
            legacy_model.tokenizer, legacy_state
        ).thermal_layout
        is None
    )
