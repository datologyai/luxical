from __future__ import annotations

import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest
import torch
from numpy.typing import NDArray

from luxical.builders import build_model_from_ngram_summary
from luxical.model import LuxicalEmbeddingModel
from luxical.ngrams import NgramSummary
from luxical.sparse_to_dense import EmbeddingTierSpec
from tests.testing_utils import create_test_arrow_tokenizer, create_test_model


def _make_tiered_model(
    *,
    thermal: bool = False,
    seed: int = 17,
) -> tuple[LuxicalEmbeddingModel, list[str]]:
    ngrams = np.array(
        [
            [1, 0xFFFFFFFF, 0xFFFFFFFF],
            [2, 0xFFFFFFFF, 0xFFFFFFFF],
            [3, 0xFFFFFFFF, 0xFFFFFFFF],
            [4, 0xFFFFFFFF, 0xFFFFFFFF],
            [5, 0xFFFFFFFF, 0xFFFFFFFF],
            [1, 2, 0xFFFFFFFF],
            [2, 3, 0xFFFFFFFF],
            [3, 4, 0xFFFFFFFF],
            [4, 5, 0xFFFFFFFF],
            [1, 2, 3],
            [2, 3, 4],
            [3, 4, 5],
        ],
        dtype=np.uint32,
    )
    counts = np.arange(1, len(ngrams) + 1, dtype=np.int64) * 10
    summary = NgramSummary(
        ngrams=ngrams,
        approximate_counts=counts,
        total_ngrams_seen=int(counts.sum()),
        hash_collisions_skipped=0,
    )
    tiers = (
        EmbeddingTierSpec(vocab_size=4, embedding_dim=8, num_shards=2),
        EmbeddingTierSpec(vocab_size=4, embedding_dim=6, num_shards=2),
        EmbeddingTierSpec(vocab_size=4, embedding_dim=4, num_shards=3),
    )
    model = build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_tiers=tiers,
        mlp_dims=(16, 6),
        thermal_temperatures=(0.02, 0.05, 0.2) if thermal else None,
        dense_layer_init_seed=seed,
    )
    texts = [
        "luxical sparse dense runtime model",
        "dense runtime model luxical sparse dense",
        "",
        "completely_unknown_token",
        "luxical sparse dense luxical sparse dense runtime",
    ]
    return model, texts


def test_import_luxical_and_load_model_do_not_import_numba(tmp_path) -> None:
    from luxical.checkpoints import save_model

    model = create_test_model()
    ckpt_dir = tmp_path / "no_numba_ckpt"
    save_model(model, ckpt_dir)

    script = (
        "import sys, luxical, luxical.ngrams; "
        f"m = luxical.load_model({str(ckpt_dir)!r}); "
        "out = m.batch_embed_texts(['luxical sparse runtime', '']); "
        "assert out.shape == (2, m.embedding_dim); "
        "assert 'numba' not in sys.modules, 'numba was eagerly imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _reference_fnv1a_i64(row: NDArray[np.uint32]) -> int:
    h = 14_695_981_039_346_656_037
    mask = (1 << 64) - 1
    for b in row.tobytes():
        h = ((h ^ b) * 1_099_511_628_211) & mask
    return h - (1 << 64) if h >= (1 << 63) else h


def test_rust_hash_ngrams_matches_fnv1a_bit_for_bit() -> None:
    from luxical._native import hash_ngrams

    rng = np.random.default_rng(42)
    ngrams = rng.integers(0, 50_000, size=(128, 5), dtype=np.uint32)
    ngrams[:32, 3:] = np.uint32(0xFFFFFFFF)
    ngrams[32:64, 1:] = np.uint32(0xFFFFFFFF)

    rust_hashes = hash_ngrams(ngrams)
    ref_hashes = np.array([_reference_fnv1a_i64(row) for row in ngrams], dtype=np.int64)
    np.testing.assert_array_equal(rust_hashes, ref_hashes)


@pytest.mark.parametrize("thermal", [False, True])
def test_fused_sharded_csr_matches_staged_pipeline(thermal: bool) -> None:
    model, texts = _make_tiered_model(thermal=thermal)

    with torch.inference_mode():
        tokens = model.tokenize(texts)
        csr = model.lexical_featurize(tokens)
        sharded_ref = model.shard_lexical_features(csr)
        emb_ref = model.project_sparse_to_dense(sharded_ref).numpy()

        emb_list = model.batch_embed_texts(texts)
        emb_arrow = model.batch_embed_texts(pa.array(texts, type=pa.string()))
        emb_large_arrow = model.batch_embed_texts(
            pa.array(texts, type=pa.large_string())
        )
        emb_tokens = model.embed_tokens(tokens).numpy()

    np.testing.assert_allclose(emb_list, emb_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(emb_arrow, emb_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(emb_large_arrow, emb_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(emb_tokens, emb_ref, rtol=1e-5, atol=1e-6)


def test_embed_texts_preserves_autograd_gradients_during_training() -> None:
    model, texts = _make_tiered_model(thermal=False)
    model.train()

    out_fused = model.embed_texts(texts)
    assert out_fused.requires_grad
    target = torch.randn(
        out_fused.shape,
        generator=torch.Generator().manual_seed(0),
        dtype=out_fused.dtype,
    )
    (out_fused * target).sum().backward()
    fused_grads = [
        w.grad.clone()
        for w in model.dense_projector.embedding_bag.tier_weights
        if w.grad is not None
    ]
    assert len(fused_grads) == len(model.dense_projector.embedding_bag.tier_weights)

    model.dense_projector.zero_grad()
    tokens = model.tokenize(texts)
    sharded = model.shard_lexical_features(model.lexical_featurize(tokens))
    out_ref = model.project_sparse_to_dense(sharded)
    (out_ref * target).sum().backward()
    ref_grads = [
        w.grad.clone()
        for w in model.dense_projector.embedding_bag.tier_weights
        if w.grad is not None
    ]

    torch.testing.assert_close(
        out_fused.detach(), out_ref.detach(), rtol=1e-5, atol=1e-6
    )
    for g_fused, g_ref in zip(fused_grads, ref_grads, strict=True):
        torch.testing.assert_close(g_fused, g_ref, rtol=1e-4, atol=1e-5)


def test_bare_str_and_bytes_rejected_by_native_text_batch() -> None:
    model, _ = _make_tiered_model()
    with pytest.raises(TypeError):
        model.tokenizer.tokenize("bare string")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model.embed_texts("bare string")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        model.embed_texts(b"bare bytes")  # type: ignore[arg-type]


def test_chunked_array_and_null_handling() -> None:
    model, texts = _make_tiered_model()

    # Multi-chunk string and large_string ChunkedArrays (including nulls).
    texts_with_null = [texts[0], None, texts[1], texts[2], texts[3], texts[4]]
    ref_arr = pa.array(texts_with_null, type=pa.string())
    chunked_str = pa.chunked_array(
        [
            pa.array(texts_with_null[:2], type=pa.string()),
            pa.array(texts_with_null[2:], type=pa.string()),
        ]
    )
    chunked_large = pa.chunked_array(
        [
            pa.array(texts_with_null[:3], type=pa.large_string()),
            pa.array(texts_with_null[3:], type=pa.large_string()),
        ]
    )

    emb_ref = model.batch_embed_texts(ref_arr)
    emb_chunked_str = model.batch_embed_texts(chunked_str, batch_size=2)
    emb_chunked_large = model.batch_embed_texts(chunked_large, batch_size=4)
    np.testing.assert_allclose(emb_chunked_str, emb_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(emb_chunked_large, emb_ref, rtol=1e-5, atol=1e-6)
    assert len(model.tokenize(chunked_str)) == len(texts_with_null)

    # Empty 0-chunk ChunkedArray.
    empty_chunked = pa.chunked_array([], type=pa.string())
    assert model.batch_embed_texts(empty_chunked).shape == (0, model.embedding_dim)

    # Non-string ChunkedArray is rejected.
    with pytest.raises(TypeError):
        model.embed_texts(pa.chunked_array([[1, 2, 3]]))

    # Python sequences containing None are strictly rejected (use PyArrow for nulls).
    with pytest.raises(TypeError, match="non-null str"):
        model.tokenizer.tokenize(["hello", None])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="non-null str"):
        model.embed_texts(["hello", None])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "bad_offsets",
    [
        np.array([], dtype=np.int64),
        np.array([-1, 2], dtype=np.int64),
        np.array([0, 3, 2], dtype=np.int64),
        np.array([0, 10], dtype=np.int64),
    ],
)
def test_native_featurizer_rejects_malformed_doc_offsets(
    bad_offsets: np.ndarray,
) -> None:
    model, _ = _make_tiered_model()
    featurizer = model.lexical_feature_extractor.native_featurizer
    tokens = np.array([1, 2, 3], dtype=np.uint32)
    tier_specs = [
        (t.vocab_size, t.num_shards) for t in model.dense_projector.embedding_tiers
    ]

    with pytest.raises(ValueError):
        featurizer.bow_from_flat_tokens(tokens, bad_offsets)
    with pytest.raises(ValueError):
        featurizer.tfidf_from_flat_tokens(tokens, bad_offsets)
    with pytest.raises(ValueError):
        featurizer.flat_tokens_to_sharded_csr(tokens, bad_offsets, tier_specs)


def test_arrow_large_list_slices_and_nulls_handled_accurately() -> None:
    model, texts = _make_tiered_model()
    token_arrow = model.tokenizer.tokenize(
        pa.array(texts, type=pa.string()), add_special_tokens=False
    )
    sliced = token_arrow.slice(1, 3)
    with torch.inference_mode():
        emb_sliced = model.embed_tokens(sliced).numpy()
        emb_ref = model.embed_texts(texts[1:4]).numpy()
    np.testing.assert_allclose(emb_sliced, emb_ref, rtol=1e-5, atol=1e-6)

    with_nulls = pa.array([[1, 2], None, [3, 4]], type=pa.large_list(pa.uint32()))
    without_nulls = [
        np.array([1, 2], dtype=np.uint32),
        np.empty(0, dtype=np.uint32),
        np.array([3, 4], dtype=np.uint32),
    ]
    with torch.inference_mode():
        emb_nulls = model.embed_tokens(with_nulls).numpy()
        emb_empty = model.embed_tokens(without_nulls).numpy()
    np.testing.assert_allclose(emb_nulls, emb_empty, rtol=1e-5, atol=1e-6)


def test_empty_batches_and_invalid_batch_size() -> None:
    model, texts = _make_tiered_model()
    with torch.inference_mode():
        assert model.embed_texts([]).shape == (0, model.embedding_dim)
        assert model.embed_tokens([]).shape == (0, model.embedding_dim)
        assert model.batch_embed_texts([]).shape == (0, model.embedding_dim)
        assert model.batch_embed_texts(pa.array([], type=pa.string())).shape == (
            0,
            model.embedding_dim,
        )

    with pytest.raises(ValueError, match="batch_size"):
        model.batch_embed_texts(texts, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        model.batch_embed_texts(texts, batch_size=-4)
    with pytest.raises(ValueError, match="1D"):
        model.embed_tokens([np.zeros((2, 2), dtype=np.uint32)])
