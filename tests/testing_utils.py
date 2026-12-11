from __future__ import annotations

from pathlib import Path

import numba
import numpy as np
from numba.typed import Dict as NumbaTypedDict

from arrow_tokenize import ArrowTokenizer
from luxical.checkpoints import (
    LEGACY_MODEL_FORMAT_VERSION,
    _dense_layers_as_numpy,
    unpack_integer_dict,
)
from luxical.lexical_features import LexicalFeatureExtractor
from luxical.misc_utils import open_binary_path
from luxical.model import LuxicalEmbeddingModel
from luxical.ngrams import build_ngram_hash_to_idx_map
from luxical.sparse_to_dense import EmbeddingTierSpec, SparseToDenseNetwork


_WORDLEVEL_TOKENIZER_JSON = (
    '{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],'
    '"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,'
    '"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"luxical":1,'
    '"sparse":2,"dense":3,"runtime":4,"model":5},"unk_token":"[UNK]"}}'
)


def create_test_arrow_tokenizer() -> ArrowTokenizer:
    return ArrowTokenizer(_WORDLEVEL_TOKENIZER_JSON)


def create_test_model(*, legacy_embedding_relu: bool = False) -> LuxicalEmbeddingModel:
    tokenizer = create_test_arrow_tokenizer()
    vocabulary_ngrams = np.array([[1], [2], [3], [4], [5]], dtype=np.uint32)
    ngram_index_by_hash = NumbaTypedDict.empty(numba.types.int64, numba.types.uint32)
    build_ngram_hash_to_idx_map(vocabulary_ngrams, ngram_index_by_hash)
    idf_values = np.array([1.1, 0.9, 1.3, 1.0, 0.8], dtype=np.float32)
    layers = [
        np.array(
            [
                [0.2, -0.4, 0.5, 0.1, 0.3],
                [-0.1, 0.6, 0.2, -0.3, 0.4],
                [0.7, 0.1, -0.2, 0.5, -0.6],
                [0.3, 0.2, 0.4, -0.5, 0.1],
            ],
            dtype=np.float32,
        ),
        np.array(
            [
                [0.3, -0.2, 0.5, 0.1],
                [-0.6, 0.4, 0.2, 0.7],
                [0.2, 0.3, -0.5, 0.6],
            ],
            dtype=np.float32,
        ),
    ]
    return LuxicalEmbeddingModel(
        tokenizer=tokenizer,
        lexical_feature_extractor=LexicalFeatureExtractor(
            vocabulary_ngrams=vocabulary_ngrams,
            ngram_index_by_hash=ngram_index_by_hash,
            idf_values=idf_values,
        ),
        dense_projector=SparseToDenseNetwork(
            embedding_tiers=(
                EmbeddingTierSpec(vocab_size=5, embedding_dim=4, num_shards=1),
            ),
            tier_layers=[layers[0]],
            dense_layers=layers[1:],
            _legacy_embedding_relu=legacy_embedding_relu,
        ),
    )


def write_legacy_npz_fixture(model: LuxicalEmbeddingModel, path: str | Path) -> None:
    """Create a version-1 fixture to exercise the legacy reader."""
    ngram_keys, ngram_values = unpack_integer_dict(
        model.lexical_feature_extractor.ngram_index_by_hash
    )
    layers = _dense_layers_as_numpy(model.dense_projector)
    with open_binary_path(str(path), "wb") as checkpoint:
        np.savez(
            checkpoint,
            allow_pickle=False,
            tokenizer=np.frombuffer(model.tokenizer.to_str().encode(), dtype=np.uint8),
            version=np.array([LEGACY_MODEL_FORMAT_VERSION], dtype=np.int64),
            recognized_ngrams=model.lexical_feature_extractor.vocabulary_ngrams,
            ngram_hash_to_ngram_idx_keys=ngram_keys,
            ngram_hash_to_ngram_idx_values=ngram_values,
            idf_values=model.lexical_feature_extractor.idf_values,
            num_nn_layers=np.array([len(layers)], dtype=np.int64),
            **{f"nn_layer_{index}": layer for index, layer in enumerate(layers)},
        )


def assert_same_ngram_maps(
    left: NumbaTypedDict[np.int64, np.uint32],
    right: NumbaTypedDict[np.int64, np.uint32],
) -> None:
    assert len(left) == len(right)
    for key in left.keys():
        assert key in right
        assert right[key] == left[key]


def assert_same_model_state(
    left: LuxicalEmbeddingModel, right: LuxicalEmbeddingModel
) -> None:
    assert left.tokenizer.to_str() == right.tokenizer.to_str()
    assert left.thermal_layout == right.thermal_layout
    np.testing.assert_array_equal(
        left.lexical_feature_extractor.vocabulary_ngrams,
        right.lexical_feature_extractor.vocabulary_ngrams,
    )
    assert_same_ngram_maps(
        left.lexical_feature_extractor.ngram_index_by_hash,
        right.lexical_feature_extractor.ngram_index_by_hash,
    )
    np.testing.assert_array_equal(
        left.lexical_feature_extractor.idf_values,
        right.lexical_feature_extractor.idf_values,
    )
    assert left.dense_projector.embedding_tiers == right.dense_projector.embedding_tiers
    assert (
        left.dense_projector.has_legacy_embedding_relu
        == right.dense_projector.has_legacy_embedding_relu
    )
    left_layers = _dense_layers_as_numpy(left.dense_projector)
    right_layers = _dense_layers_as_numpy(right.dense_projector)
    assert len(left_layers) == len(right_layers)
    for left_layer, right_layer in zip(
        left_layers,
        right_layers,
        strict=True,
    ):
        np.testing.assert_array_equal(left_layer, right_layer)
