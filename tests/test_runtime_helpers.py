from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from luxical._native import SpaceSavingAccumulator, hash_ngrams
from luxical.checkpoints import load_model, save_model
from luxical.lexical_features import LexicalFeatureExtractor
from luxical.model import LuxicalEmbeddingModel
from luxical.ngrams import space_saving_ngram_summary
from luxical.sparse_to_dense import (
    EmbeddingTierSpec,
    ShardedCsrBatch,
    SparseTieredEmbeddingBag,
    SparseToDenseNetwork,
    TierCsrBatch,
)
from luxical.tokenization import ArrowTokenizer


def _sample_wordlevel_tokenizer() -> ArrowTokenizer:
    return ArrowTokenizer(
        """{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {"<unk>": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4},
            "unk_token": "<unk>"
          }
        }"""
    )


def test_arrow_tokenizer_truncate_max_length() -> None:
    tok = _sample_wordlevel_tokenizer()
    texts = pa.array(["alpha beta gamma delta", "beta", None, ""], type=pa.string())
    full = tok.tokenize(texts, add_special_tokens=False)
    trunc = tok.tokenize(texts, add_special_tokens=False, truncate_max_length=2)
    assert full.to_pylist() == [[1, 2, 3, 4], [2], None, []]
    assert trunc.to_pylist() == [[1, 2], [2], None, []]


def test_native_space_saving_update_texts_matches_token_stream() -> None:
    tok = _sample_wordlevel_tokenizer()
    texts = pa.array(
        ["alpha beta gamma", "alpha beta delta", "beta gamma delta", None, "alpha"],
        type=pa.string(),
    )
    token_lists = tok.tokenize(texts, add_special_tokens=False)
    token_arrays = [
        np.asarray(row if row is not None else [], dtype=np.uint32)
        for row in token_lists.to_pylist()
    ]
    ref = space_saving_ngram_summary(
        token_arrays,
        max_ngram_length=3,
        num_top_items=100,
        num_shards=2,
        random_seed=7,
    )
    native = SpaceSavingAccumulator(3, 100, 2, None, 7)
    assert native.update_texts(tok, texts, add_special_tokens=False) == len(texts)
    ngs, counts, seen, collisions = native.finish()
    np.testing.assert_array_equal(ngs, ref.ngrams)
    np.testing.assert_array_equal(counts, ref.approximate_counts)
    assert seen == ref.total_ngrams_seen
    assert collisions == ref.hash_collisions_skipped


def test_sharded_csr_batch_select_rows_matches_slice() -> None:
    # 3 docs, 2 shards each => 6 bags
    tier = TierCsrBatch(
        vocab_size=64,
        num_shards=2,
        offsets=torch.tensor([0, 1, 2, 2, 4, 5, 5], dtype=torch.int64),
        indices=torch.tensor([10, 11, 20, 21, 30], dtype=torch.int64),
        values=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32),
    )
    batch = ShardedCsrBatch(batch_size=3, vocab_size=64, tiers=(tier,))
    gathered = batch.select_rows([2, 0, 1])
    assert gathered.batch_size == 3
    out_tier = gathered.tiers[0]
    np.testing.assert_array_equal(out_tier.offsets.numpy(), [0, 1, 1, 2, 3, 3, 5])
    np.testing.assert_array_equal(out_tier.indices.numpy(), [30, 10, 11, 20, 21])
    np.testing.assert_array_equal(out_tier.values.numpy(), [5.0, 1.0, 2.0, 3.0, 4.0])


def test_load_model_mmap_and_fp16_embedding_bag(tmp_path: Path) -> None:
    tok = _sample_wordlevel_tokenizer()
    ngrams = np.array([[1, 2**32 - 1], [2, 2**32 - 1], [3, 2**32 - 1]], dtype=np.uint32)
    extractor = LexicalFeatureExtractor(
        vocabulary_ngrams=ngrams,
        ngram_keys=hash_ngrams(ngrams),
        ngram_values=np.arange(len(ngrams), dtype=np.uint32),
        idf_values=np.array([1.0, 1.2, 1.5], dtype=np.float32),
    )
    rng = np.random.default_rng(0)
    tiers = (EmbeddingTierSpec(vocab_size=3, embedding_dim=8, num_shards=1),)
    dense = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[rng.standard_normal((8, 3)).astype(np.float32)],
        dense_layers=[rng.standard_normal((4, 8)).astype(np.float32)],
    )
    model = LuxicalEmbeddingModel(tok, extractor, dense)
    ckpt = tmp_path / "ckpt"
    save_model(model, ckpt)

    loaded_fp32 = load_model(ckpt)
    loaded_fp16 = load_model(ckpt, embedding_bag_dtype=torch.float16)
    assert isinstance(
        loaded_fp16.dense_projector.embedding_bag, SparseTieredEmbeddingBag
    )
    assert loaded_fp16.dense_projector.embedding_bag.weight_dtype == torch.float16
    assert loaded_fp16.dense_projector.dense_layers[0].dtype == torch.float32

    texts = ["alpha beta", "gamma"]
    ref = loaded_fp32.batch_embed_texts(texts)
    actual = loaded_fp16.batch_embed_texts(texts)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, ref, atol=2e-3, rtol=2e-3)
