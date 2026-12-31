from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

from luxical import (
    EmbeddingTierSpec,
    LexicalFeatureExtractor,
    MinGRUConfig,
    SparseToDenseNetwork,
    WriteGatedMinGRUBranch,
    build_model_from_ngram_summary,
    load_model,
    save_model,
)
from luxical.checkpoints import (
    LUXICAL_V5_MODEL_FORMAT_VERSION,
    model_to_tensor_state_dict,
)
from luxical.ngrams import NgramSummary
from tests.testing_utils import create_test_arrow_tokenizer


def _build_hybrid_model(
    *,
    tok_dim: int = 16,
    state_dim: int = 12,
    max_order: int = 5,
    max_tokens: int | None = 64,
    seq_max_vocab: int = 0,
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
    seq_cfg = MinGRUConfig(
        tok_dim=tok_dim,
        state_dim=state_dim,
        max_order=max_order,
        max_tokens=max_tokens,
        seq_max_vocab=seq_max_vocab,
    )
    return build_model_from_ngram_summary(
        ngram_summary=summary,
        tokenizer=create_test_arrow_tokenizer(),
        embedding_tiers=tiers,
        mlp_dims=(24, 12),
        thermal_temperatures=(0.02, 0.1) if thermal else None,
        dense_layer_init_seed=seed,
        seq_config=seq_cfg,
    )


def test_folded_rust_matches_unfolded_pytorch_with_oov_and_multigram() -> None:
    model = _build_hybrid_model(max_order=5, max_tokens=16)
    model.eval()
    branch = model.dense_projector.seq_branch
    assert isinstance(branch, WriteGatedMinGRUBranch)
    # Set non-zero oov_emb so OOV folding parity is exercised directly.
    with torch.no_grad():
        branch.tied_embedder.oov_emb.fill_(0.25)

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
        z_rust = branch.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            native_featurizer=model.lexical_feature_extractor.native_featurizer,
            use_folded_cpu=True,
        )
        z_torch = branch.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            native_featurizer=model.lexical_feature_extractor.native_featurizer,
            use_folded_cpu=False,
        )

    assert z_rust.shape == z_torch.shape == (len(texts), 2 * branch.state_dim)
    np.testing.assert_allclose(
        z_rust.numpy(), z_torch.numpy(), atol=1.5e-2, rtol=1.5e-2
    )
    # Order sensitivity: reversed text must produce a distinct sequence representation.
    assert not torch.allclose(z_rust[0], z_rust[1], atol=1e-4)


def test_seq_max_vocab_cap_parity_between_rust_and_pytorch() -> None:
    model = _build_hybrid_model(max_order=5, max_tokens=32, seq_max_vocab=7)
    model.eval()
    branch = model.dense_projector.seq_branch
    assert isinstance(branch, WriteGatedMinGRUBranch)
    table = branch.fold_for_cpu(model.dense_projector.embedding_bag)
    assert table.qtable.shape == (7, 5 * branch.state_dim + 2)

    texts = [
        "luxical sparse dense runtime model",
        "runtime dense sparse luxical",
        "unknown_tok",
    ]
    sharded = model.featurize_texts_to_sharded_csr(texts)
    assert sharded.flat_tokens is not None and sharded.doc_offsets is not None

    with torch.inference_mode():
        z_rust = branch.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            native_featurizer=model.lexical_feature_extractor.native_featurizer,
            use_folded_cpu=True,
        )
        z_torch = branch.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            native_featurizer=model.lexical_feature_extractor.native_featurizer,
            use_folded_cpu=False,
        )
    np.testing.assert_allclose(
        z_rust.numpy(), z_torch.numpy(), atol=1.5e-2, rtol=1.5e-2
    )


def test_training_autograd_flows_to_bag_and_seq_parameters() -> None:
    model = _build_hybrid_model(max_order=5, max_tokens=32)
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

    seq_params = model.dense_projector.seq_branch_parameters()
    lex_params = model.dense_projector.lexical_and_fusion_parameters()
    assert len(seq_params) > 0 and len(lex_params) > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in seq_params)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.dense_projector.embedding_bag.parameters()
    )


def test_v5_checkpoint_roundtrip_float_and_u8_without_folded_table_on_disk(
    tmp_path: Path,
) -> None:
    model = _build_hybrid_model(thermal=True, seq_max_vocab=10)
    model.eval()
    texts = pa.array(
        ["luxical sparse dense runtime model", "dense model", None, ""],
        type=pa.string(),
    )
    ref = model.batch_embed_texts(texts)

    # 1. Float32 v5 round-trip
    fp32_dir = tmp_path / "hybrid_fp32"
    save_model(model, fp32_dir)
    state_fp32 = model_to_tensor_state_dict(model)
    assert int(state_fp32["embedder.version"].item()) == LUXICAL_V5_MODEL_FORMAT_VERSION
    assert "embedder.seq_config" in state_fp32
    assert not any("qtable" in k for k in state_fp32)

    loaded_fp32 = load_model(fp32_dir)
    assert loaded_fp32.has_seq_branch
    np.testing.assert_allclose(loaded_fp32.batch_embed_texts(texts), ref, atol=1e-5)

    # 2. Quantized u8 BoW + live-folded seq v5 round-trip
    q_model = model.quantize_embedding_bag()
    q_dir = tmp_path / "hybrid_u8"
    save_model(q_model, q_dir)
    state_q = model_to_tensor_state_dict(q_model)
    assert not any("qtable" in k for k in state_q)

    loaded_q = load_model(q_dir)
    assert loaded_q.has_seq_branch
    assert loaded_q.dense_projector.is_embedding_bag_quantized
    q_emb = loaded_q.batch_embed_texts(texts)
    assert q_emb.shape == ref.shape
    np.testing.assert_allclose(q_emb, ref, atol=5e-2, rtol=5e-2)

    # 3. Dequantize back to float32 cleanly
    deq = loaded_q.dequantize_embedding_bag()
    assert not deq.dense_projector.is_embedding_bag_quantized
    np.testing.assert_allclose(deq.batch_embed_texts(texts), q_emb, atol=1e-2)


def test_embed_tokens_matches_embed_texts_for_hybrid_model() -> None:
    model = _build_hybrid_model()
    model.eval()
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


def test_quantized_bag_per_index_unfolded_matches_folded_cpu() -> None:
    model = _build_hybrid_model(seq_max_vocab=10)
    q_model = model.quantize_embedding_bag()
    sb = q_model.dense_projector.seq_branch
    assert sb is not None
    texts = [
        "luxical sparse dense runtime model",
        "unknown_oov sparse model",
        "",
    ]
    sharded = q_model.featurize_texts_to_sharded_csr(texts)
    assert sharded.flat_tokens is not None and sharded.doc_offsets is not None
    with torch.inference_mode():
        folded = sb.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            q_model.dense_projector.embedding_bag,
            native_featurizer=q_model.lexical_feature_extractor.native_featurizer,
            use_folded_cpu=True,
        )
        unfolded = sb.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            q_model.dense_projector.embedding_bag,
            native_featurizer=q_model.lexical_feature_extractor.native_featurizer,
            use_folded_cpu=False,
        )
    np.testing.assert_allclose(folded.numpy(), unfolded.numpy(), atol=3e-2, rtol=3e-2)


def test_load_state_dict_invalidates_folded_cache() -> None:
    model = _build_hybrid_model()
    model.eval()
    sb = model.dense_projector.seq_branch
    assert sb is not None
    texts = ["luxical sparse dense runtime model"]
    with torch.inference_mode():
        before = model.embed_texts(texts).numpy()
    assert sb._folded_cpu_table is not None

    sd = {k: v.clone() for k, v in sb.state_dict().items()}
    sd["proj_fwd.bias"] = sd["proj_fwd.bias"] + 1.5
    sb.load_state_dict(sd)
    assert sb._folded_cpu_table is None
    with torch.inference_mode():
        after = model.embed_texts(texts).numpy()
    assert not np.allclose(before, after, atol=1e-3)


def test_hybrid_bfloat16_forward_matches_fp32() -> None:
    model = _build_hybrid_model()
    model.eval()
    texts = ["luxical sparse dense runtime model", "model runtime"]
    sharded = model.featurize_texts_to_sharded_csr(texts)
    assert sharded.flat_tokens is not None and sharded.doc_offsets is not None
    sb = model.dense_projector.seq_branch
    assert sb is not None
    with torch.inference_mode():
        fp32_out = sb.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            use_folded_cpu=False,
        )
    model.dense_projector.to(dtype=torch.bfloat16)
    with torch.inference_mode():
        bf16_out = sb.forward_ragged(
            sharded.flat_tokens,
            sharded.doc_offsets,
            model.dense_projector.embedding_bag,
            use_folded_cpu=False,
        )
    np.testing.assert_allclose(bf16_out.float().numpy(), fp32_out.numpy(), atol=5e-2)


def test_direct_dense_projector_call_without_featurizer_preserves_multigrams() -> None:
    model = _build_hybrid_model(max_order=5)
    model.eval()
    texts = ["luxical sparse dense runtime model", "model runtime dense sparse luxical"]
    sharded = model.featurize_texts_to_sharded_csr(texts)
    with torch.inference_mode():
        via_model = model.project_sparse_to_dense(sharded).numpy()
        via_projector = model.dense_projector(sharded).numpy()
    np.testing.assert_allclose(via_projector, via_model, atol=2e-2, rtol=2e-2)


def test_deepcopy_and_getstate_omit_folded_cpu_table() -> None:
    model = _build_hybrid_model()
    model.eval()
    sb = model.dense_projector.seq_branch
    assert sb is not None
    with torch.inference_mode():
        model.embed_texts(["luxical sparse dense runtime model"])
    orig_table = sb._folded_cpu_table
    assert orig_table is not None

    assert sb.__getstate__()["_folded_cpu_table"] is None
    sb_copy = copy.deepcopy(sb)
    assert sb_copy._folded_cpu_table is None
    assert sb._folded_cpu_table is orig_table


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

    cfg = MinGRUConfig(tok_dim=16, state_dim=16, max_order=7)
    sb = WriteGatedMinGRUBranch(
        config=cfg,
        vocab_size=high_tok + 10,
        vocabulary_ngrams=vocab_ngrams,
        idf_values=idf,
        tier_specs=tiers,
    ).eval()
    net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[torch.randn(16, 5) * 0.2],
        dense_layers=[torch.randn(8, 16 + sb.output_dim) * 0.2],
        seq_branch=sb,
    ).eval()
    featurizer = LexicalFeatureExtractor.from_vocabulary_ngrams(
        vocab_ngrams, idf
    ).native_featurizer

    seq = np.array([high_tok + i for i in range(7)], dtype=np.uint32)
    offsets = np.array([0, 7], dtype=np.int64)
    token_ids = torch.from_numpy(seq.astype(np.int64)).unsqueeze(0)
    mask = torch.ones_like(token_ids, dtype=torch.bool)
    vidxs = sb.tied_embedder.lookup_all_orders(token_ids, mask)
    assert len(vidxs) == 7
    assert int(vidxs[0][0, 0].item()) == 0
    assert int(vidxs[1][0, 1].item()) == 1
    assert int(vidxs[5][0, 5].item()) == 2
    assert int(vidxs[6][0, 6].item()) == 3
    assert int(vidxs[0][0, 6].item()) == 4

    with torch.inference_mode():
        folded = sb.forward_ragged(
            seq, offsets, net.embedding_bag, native_featurizer=featurizer
        ).numpy()
        unfolded = sb.forward_ragged(
            seq, offsets, net.embedding_bag, use_folded_cpu=False
        ).numpy()
    np.testing.assert_allclose(folded, unfolded, atol=2e-2, rtol=2e-2)


def test_hybrid_sharded_csr_batch_select_rows_preserves_tokens() -> None:
    model = _build_hybrid_model(max_order=2)
    texts = ["hello world alpha", "beta gamma", "world alpha beta"]
    batch = model.featurize_texts_to_sharded_csr(texts)
    order = [2, 0]
    sub = batch.select_rows(order)
    with torch.inference_mode():
        full_embs = model.project_sparse_to_dense(batch).numpy()
        sub_embs = model.project_sparse_to_dense(sub).numpy()
    np.testing.assert_allclose(sub_embs, full_embs[order], atol=1e-5)
