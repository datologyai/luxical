from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

from luxical import (
    CURRENT_MODEL_FORMAT_VERSION,
    EmbeddingTierSpec,
    LexicalFeatureExtractor,
    SequenceEncoder,
    SequenceEncoderConfig,
    SequenceLookupTable,
    SparseToDenseNetwork,
    build_model_from_ngram_summary,
    load_model,
    save_model,
)
from luxical.checkpoints import model_to_tensor_state_dict
from luxical.ngrams import NgramSummary
from tests.testing_utils import create_test_arrow_tokenizer, create_test_model


def _build_hybrid_model(
    *,
    token_dim: int = 16,
    state_dim: int = 12,
    max_ngram_order: int = 5,
    max_tokens: int | None = 64,
    max_vocab_size: int = 0,
    thermal: bool = False,
    seed: int = 7,
):
    # Ascending frequency order (row V-1 most frequent) with orders 1..5.
    ngrams = np.array(
        [
            [1, 2, 3, 4, 5],
            [2, 3, 4, 5, 0xFFFFFFFF],
            [1, 2, 3, 0xFFFFFFFF, 0xFFFFFFFF],
            [2, 3, 4, 0xFFFFFFFF, 0xFFFFFFFF],
            [3, 4, 5, 0xFFFFFFFF, 0xFFFFFFFF],
            [1, 2, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [2, 3, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [3, 4, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [4, 5, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [5, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [4, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [3, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [2, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
            [1, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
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
        EmbeddingTierSpec(vocab_size=5, embedding_dim=8, num_shards=1),
        EmbeddingTierSpec(vocab_size=5, embedding_dim=6, num_shards=1),
        EmbeddingTierSpec(vocab_size=4, embedding_dim=4, num_shards=1),
    )
    seq_cfg = SequenceEncoderConfig(
        token_dim=token_dim,
        state_dim=state_dim,
        max_ngram_order=max_ngram_order,
        max_tokens=max_tokens,
        max_vocab_size=max_vocab_size,
    )
    return build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_tiers=tiers,
        mlp_dims=(24, 12),
        thermal_temperatures=(0.02, 0.1) if thermal else None,
        dense_layer_init_seed=seed,
        sequence_encoder_config=seq_cfg,
    )


def test_pure_bow_model_has_none_sequence_encoder() -> None:
    bow_model = create_test_model()
    assert bow_model.sequence_encoder is None
    assert not bow_model.has_sequence_encoder
    assert bow_model.with_sequence_lookup_table().sequence_encoder is None
    assert bow_model.without_sequence_lookup_table().sequence_encoder is None


def test_lookup_table_rust_matches_pytorch_with_oov_and_multigram() -> None:
    model = _build_hybrid_model(max_ngram_order=5, max_tokens=16)
    model.eval()
    encoder = model.sequence_encoder
    assert isinstance(encoder, SequenceEncoder)
    # Set non-zero oov_emb so OOV lookup-table parity is exercised directly.
    with torch.no_grad():
        encoder.tied_embedder.oov_emb.fill_(0.25)

    texts = [
        "luxical sparse dense runtime model",
        "model runtime dense sparse luxical",
        "",
        "completely_unknown_oov_word luxical unknown_two",
        "luxical sparse dense runtime model " * 6,  # triggers max_tokens=16 truncation
    ]
    sharded = model.featurize_texts_to_sharded_csr(texts)
    assert sharded.flat_tokens is not None and sharded.doc_offsets is not None

    with torch.inference_mode():
        assert encoder.lookup_table is None
        z_torch = encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            native_featurizer=model.lexical_feature_extractor.native_featurizer,
        )
        fast_model = model.with_sequence_lookup_table()
        assert encoder.lookup_table is None  # shallow copy does not mutate original
        assert fast_model.sequence_encoder is not None
        assert isinstance(fast_model.sequence_encoder.lookup_table, SequenceLookupTable)
        z_rust = fast_model.sequence_encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            fast_model.dense_projector.embedding_bag,
            native_featurizer=fast_model.lexical_feature_extractor.native_featurizer,
        )

    assert z_rust.shape == z_torch.shape == (len(texts), 2 * encoder.state_dim)
    np.testing.assert_allclose(
        z_rust.numpy(), z_torch.numpy(), atol=1.5e-2, rtol=1.5e-2
    )
    # Order sensitivity: reversed text must produce a distinct sequence representation.
    assert not torch.allclose(z_rust[0], z_rust[1], atol=1e-4)


def test_max_vocab_size_cap_parity_between_rust_and_pytorch() -> None:
    model = _build_hybrid_model(max_ngram_order=5, max_tokens=32, max_vocab_size=7)
    model.eval()
    encoder = model.sequence_encoder
    assert isinstance(encoder, SequenceEncoder)

    texts = [
        "luxical sparse dense runtime model",
        "runtime dense sparse luxical",
        "unknown_tok",
    ]
    sharded = model.featurize_texts_to_sharded_csr(texts)
    assert sharded.flat_tokens is not None and sharded.doc_offsets is not None

    with torch.inference_mode():
        z_torch = encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            native_featurizer=model.lexical_feature_extractor.native_featurizer,
        )
        table = encoder.compute_inference_lookup_table(
            model.dense_projector.embedding_bag
        )
        assert table.qtable.shape == (7, 5 * encoder.state_dim + 2)
        encoder.lookup_table = table
        z_rust = encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            native_featurizer=model.lexical_feature_extractor.native_featurizer,
        )
    np.testing.assert_allclose(
        z_rust.numpy(), z_torch.numpy(), atol=1.5e-2, rtol=1.5e-2
    )


def test_training_autograd_flows_to_bag_and_sequence_encoder_parameters() -> None:
    model = _build_hybrid_model(max_ngram_order=5, max_tokens=32)
    model.train()
    texts = [
        "luxical sparse dense runtime model",
        "dense runtime model luxical",
        "unknown_token luxical",
    ]
    emb = model.embed_texts(texts)
    assert emb.shape == (3, model.embedding_dim)
    loss = (emb**2).sum()
    loss.backward()

    seq_params = model.dense_projector.sequence_encoder_parameters()
    lex_params = model.dense_projector.lexical_and_fusion_parameters()
    assert len(seq_params) > 0 and len(lex_params) > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in seq_params)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.dense_projector.embedding_bag.parameters()
    )


def test_v5_checkpoint_roundtrip_float_and_u8_without_lookup_table_on_disk(
    tmp_path: Path,
) -> None:
    model = (
        _build_hybrid_model(thermal=True, max_vocab_size=10)
        .eval()
        .with_sequence_lookup_table()
    )
    texts = pa.array(
        ["luxical sparse dense runtime model", "dense model", None, ""],
        type=pa.string(),
    )
    ref = model.batch_embed_texts(texts)

    # 1. Float32 v5 round-trip (default builds lookup_table on CPU load)
    fp32_dir = tmp_path / "hybrid_fp32"
    save_model(model, fp32_dir)
    state_fp32 = model_to_tensor_state_dict(model)
    assert int(state_fp32["embedder.version"].item()) == CURRENT_MODEL_FORMAT_VERSION
    assert "embedder.seq_config" in state_fp32
    assert not any("qtable" in k for k in state_fp32)

    loaded_fp32 = load_model(fp32_dir)
    assert loaded_fp32.has_sequence_encoder
    assert loaded_fp32.sequence_encoder is not None
    assert loaded_fp32.sequence_encoder.lookup_table is not None
    np.testing.assert_allclose(loaded_fp32.batch_embed_texts(texts), ref, atol=1e-5)

    # Optional opt-out for fine-tuning / GPU loading
    loaded_no_table = load_model(fp32_dir, build_sequence_lookup_table=False)
    assert loaded_no_table.sequence_encoder is not None
    assert loaded_no_table.sequence_encoder.lookup_table is None
    loaded_no_table.train()  # must succeed when lookup_table is not populated

    # 2. Quantized u8 BoW + lookup-table sequence encoder v5 round-trip
    q_model = model.with_quantized_embedding_bag()
    assert q_model.sequence_encoder is not None
    assert q_model.sequence_encoder.lookup_table is not None
    q_dir = tmp_path / "hybrid_u8"
    save_model(q_model, q_dir)
    state_q = model_to_tensor_state_dict(q_model)
    assert not any("qtable" in k for k in state_q)

    loaded_q = load_model(q_dir)
    assert loaded_q.has_sequence_encoder
    assert loaded_q.dense_projector.embedding_bag.is_quantized
    assert loaded_q.sequence_encoder is not None
    assert loaded_q.sequence_encoder.lookup_table is not None
    q_emb = loaded_q.batch_embed_texts(texts)
    assert q_emb.shape == ref.shape
    np.testing.assert_allclose(q_emb, ref, atol=5e-2, rtol=5e-2)

    # 3. Dequantize back to float32 cleanly (clears lookup table so fine-tuning works)
    deq = loaded_q.with_dequantized_embedding_bag()
    assert not deq.dense_projector.embedding_bag.is_quantized
    assert deq.sequence_encoder is not None
    assert deq.sequence_encoder.lookup_table is None
    np.testing.assert_allclose(deq.batch_embed_texts(texts), q_emb, atol=1e-2)


def test_embed_tokens_matches_embed_texts_for_hybrid_model() -> None:
    model = _build_hybrid_model().eval().with_sequence_lookup_table()
    texts = ["luxical sparse dense runtime model", "", "unknown_tok"]
    tokens = model.tokenize(texts)
    with torch.inference_mode():
        by_text = model.embed_texts(texts).numpy()
        by_tok = model.embed_tokens(tokens).numpy()
    np.testing.assert_allclose(by_tok, by_text, atol=1e-6)


def test_hybrid_requires_tokens_on_sharded_batch() -> None:
    model = _build_hybrid_model()
    model.eval()
    csr = model.lexical_featurize(model.tokenize(["luxical sparse"]))
    sharded = model.shard_lexical_features(csr)
    with pytest.raises(ValueError, match="flat_tokens"):
        model.project_sparse_to_dense(sharded)


def test_quantized_bag_per_index_pytorch_matches_lookup_table_cpu() -> None:
    model = _build_hybrid_model(max_vocab_size=10)
    q_model = model.with_quantized_embedding_bag()
    encoder = q_model.sequence_encoder
    assert encoder is not None and encoder.lookup_table is not None
    texts = [
        "luxical sparse dense runtime model",
        "unknown_oov sparse model",
        "",
    ]
    sharded = q_model.featurize_texts_to_sharded_csr(texts)
    assert sharded.flat_tokens is not None and sharded.doc_offsets is not None
    with torch.inference_mode():
        via_table = encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            q_model.dense_projector.embedding_bag,
            native_featurizer=q_model.lexical_feature_extractor.native_featurizer,
        )
        no_table_model = q_model.without_sequence_lookup_table()
        assert no_table_model.sequence_encoder is not None
        via_torch = no_table_model.sequence_encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            no_table_model.dense_projector.embedding_bag,
            native_featurizer=no_table_model.lexical_feature_extractor.native_featurizer,
        )
    np.testing.assert_allclose(
        via_table.numpy(), via_torch.numpy(), atol=3e-2, rtol=3e-2
    )


def test_lookup_table_guards_train_and_load_state_dict() -> None:
    model = _build_hybrid_model().eval().with_sequence_lookup_table()
    encoder = model.sequence_encoder
    assert encoder is not None and encoder.lookup_table is not None

    with pytest.raises(RuntimeError, match="lookup_table"):
        model.train()

    sd = {k: v.clone() for k, v in encoder.state_dict().items()}
    sd["proj_fwd.bias"] = sd["proj_fwd.bias"] + 1.5
    with pytest.raises(RuntimeError, match="lookup_table"):
        encoder.load_state_dict(sd)

    texts = ["luxical sparse dense runtime model"]
    with torch.inference_mode():
        before = model.embed_texts(texts).numpy()

    encoder.lookup_table = None
    encoder.load_state_dict(sd)
    model.train()
    model.eval()
    rebuilt = model.with_sequence_lookup_table()
    with torch.inference_mode():
        after = rebuilt.embed_texts(texts).numpy()
    assert not np.allclose(before, after, atol=1e-3)


def test_hybrid_bfloat16_forward_matches_fp32() -> None:
    model = _build_hybrid_model()
    model.eval()
    texts = ["luxical sparse dense runtime model", "model runtime"]
    sharded = model.featurize_texts_to_sharded_csr(texts)
    assert sharded.flat_tokens is not None and sharded.doc_offsets is not None
    encoder = model.sequence_encoder
    assert encoder is not None
    with torch.inference_mode():
        fp32_out = encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
        )
    model.dense_projector.to(dtype=torch.bfloat16)
    with torch.inference_mode():
        bf16_out = encoder.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
        )
    np.testing.assert_allclose(bf16_out.float().numpy(), fp32_out.numpy(), atol=5e-2)


def test_direct_dense_projector_call_without_featurizer_preserves_multigrams() -> None:
    model = _build_hybrid_model(max_ngram_order=5).eval().with_sequence_lookup_table()
    texts = ["luxical sparse dense runtime model", "model runtime dense sparse luxical"]
    sharded = model.featurize_texts_to_sharded_csr(texts)
    with torch.inference_mode():
        via_model = model.project_sparse_to_dense(sharded).numpy()
        via_projector = model.dense_projector(sharded).numpy()
    np.testing.assert_allclose(via_projector, via_model, atol=2e-2, rtol=2e-2)


def test_deepcopy_and_getstate_omit_lookup_table() -> None:
    model = _build_hybrid_model().eval().with_sequence_lookup_table()
    encoder = model.sequence_encoder
    assert encoder is not None
    orig_table = encoder.lookup_table
    assert orig_table is not None

    assert encoder.__getstate__()["lookup_table"] is None
    encoder_copy = copy.deepcopy(encoder)
    assert encoder_copy.lookup_table is None
    assert encoder.lookup_table is orig_table


def test_tied_ngram_embedder_supports_arbitrary_order_and_large_vocab_ids() -> None:
    empty = np.uint32(0xFFFFFFFF)
    high_tok = 1_100_000  # Exceeds the old 2^20 bit-packing limit.
    vocab_ngrams = np.full((5, 7), empty, dtype=np.uint32)
    vocab_ngrams[0, 0] = high_tok
    vocab_ngrams[1, :2] = [high_tok, high_tok + 1]
    vocab_ngrams[2, :6] = [high_tok + i for i in range(6)]
    vocab_ngrams[3, :7] = [high_tok + i for i in range(7)]
    vocab_ngrams[4, 0] = high_tok + 6
    idf = np.array([1.0, 2.0, 3.0, 4.0, 1.5], dtype=np.float32)
    tiers = (EmbeddingTierSpec(vocab_size=5, embedding_dim=16, num_shards=1),)

    cfg = SequenceEncoderConfig(token_dim=16, state_dim=16, max_ngram_order=7)
    encoder = SequenceEncoder(
        config=cfg,
        vocab_size=high_tok + 10,
        vocabulary_ngrams=vocab_ngrams,
        idf_values=idf,
        tier_specs=tiers,
    ).eval()
    net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[torch.randn(16, 5) * 0.2],
        dense_layers=[torch.randn(8, 16 + encoder.output_dim) * 0.2],
        sequence_encoder=encoder,
    ).eval()
    featurizer = LexicalFeatureExtractor.from_vocabulary_ngrams(
        vocab_ngrams, idf
    ).native_featurizer

    seq = np.array([high_tok + i for i in range(7)], dtype=np.uint32)
    offsets = np.array([0, 7], dtype=np.int64)
    token_ids = torch.from_numpy(seq.astype(np.int64)).unsqueeze(0)
    mask = torch.ones_like(token_ids, dtype=torch.bool)
    vidxs = encoder.tied_embedder.lookup_all_orders(token_ids, mask)
    assert len(vidxs) == 7
    assert int(vidxs[0][0, 0].item()) == 0
    assert int(vidxs[1][0, 1].item()) == 1
    assert int(vidxs[5][0, 5].item()) == 2
    assert int(vidxs[6][0, 6].item()) == 3
    assert int(vidxs[0][0, 6].item()) == 4

    with torch.inference_mode():
        via_torch = encoder.forward_ragged(seq, offsets, net.embedding_bag).numpy()
        encoder.lookup_table = encoder.compute_inference_lookup_table(net.embedding_bag)
        via_table = encoder.forward_ragged(
            seq, offsets, net.embedding_bag, native_featurizer=featurizer
        ).numpy()
    np.testing.assert_allclose(via_table, via_torch, atol=2e-2, rtol=2e-2)


def test_hybrid_sharded_csr_batch_select_rows_preserves_tokens() -> None:
    model = _build_hybrid_model(max_ngram_order=2)
    texts = ["hello world alpha", "beta gamma", "world alpha beta"]
    batch = model.featurize_texts_to_sharded_csr(texts)
    order = [2, 0]
    sub = batch.select_rows(order)
    with torch.inference_mode():
        full_embs = model.project_sparse_to_dense(batch).numpy()
        sub_embs = model.project_sparse_to_dense(sub).numpy()
    np.testing.assert_allclose(sub_embs, full_embs[order], atol=1e-5)
