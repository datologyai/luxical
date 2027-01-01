from __future__ import annotations

from typing import Sequence

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from luxical.misc_utils import csr_matrix_to_torch, l2_normalize
from luxical.sparse_to_dense import (
    EmbeddingTierSpec,
    SparseTieredEmbeddingBag,
    SparseToDenseNetwork,
    shard_csr,
    tier_index_ranges,
)


def _make_test_csr_tensor() -> torch.Tensor:
    dense = np.array(
        [
            [0.5, 0.0, 1.0, 0.0, 0.0, 0.2],
            [0.0, 1.5, 0.0, 0.0, 0.7, 0.0],
            [0.3, 0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.4, 0.0, 0.0, 1.2, 0.6],
        ],
        dtype=np.float32,
    )
    return csr_matrix_to_torch(sp.csr_matrix(dense))


def _make_test_layers(device: torch.device) -> list[torch.Tensor]:
    return [
        torch.tensor(
            [
                [0.2, -0.4, 0.5, 0.1, 0.3, -0.2],
                [-0.1, 0.6, 0.2, -0.3, 0.4, 0.5],
                [0.7, 0.1, -0.2, 0.5, -0.6, 0.2],
                [0.3, 0.2, 0.4, -0.5, 0.1, 0.6],
            ],
            dtype=torch.float32,
            device=device,
        ),
        torch.tensor(
            [
                [0.3, -0.2, 0.5, 0.1],
                [-0.6, 0.4, 0.2, 0.7],
                [0.2, 0.3, -0.5, 0.6],
            ],
            dtype=torch.float32,
            device=device,
        ),
    ]


def _expand_tiered_embedding_layers(
    tier_layers: Sequence[torch.Tensor],
    tiers: Sequence[EmbeddingTierSpec],
) -> torch.Tensor:
    total_vocab = sum(t.vocab_size for t in tiers)
    total_d0 = sum(t.output_dim for t in tiers)
    expanded = tier_layers[0].new_zeros((total_d0, total_vocab))
    ranges = tier_index_ranges(tiers)
    row_offset = 0
    for layer, spec, (col_low, col_high) in zip(
        tier_layers, tiers, ranges, strict=True
    ):
        for global_col in range(col_low, col_high):
            local_col = global_col - col_low
            shard = local_col % spec.num_shards
            r0 = row_offset + shard * spec.embedding_dim
            r1 = r0 + spec.embedding_dim
            expanded[r0:r1, global_col] = layer[:, local_col]
        row_offset += spec.output_dim
    return expanded


def _reference_forward(
    bow_csr_tensor: torch.Tensor,
    tier_layers: Sequence[torch.Tensor],
    dense_layers: Sequence[torch.Tensor],
    tiers: Sequence[EmbeddingTierSpec],
    *,
    embedding_relu: bool = False,
) -> torch.Tensor:
    expanded_w0 = _expand_tiered_embedding_layers(tier_layers, tiers)
    hidden = bow_csr_tensor.to_dense() @ expanded_w0.T
    if embedding_relu:
        hidden = torch.relu(hidden)
    hidden = F.normalize(hidden, dim=-1)
    for layer in dense_layers[:-1]:
        hidden = F.normalize(torch.relu(hidden @ layer.T), dim=-1)
    return l2_normalize(hidden @ dense_layers[-1].T, dim=-1)


@pytest.mark.parametrize("legacy_relu", [False, True])
def test_sparse_to_dense_torch_module_matches_reference_on_cpu(
    legacy_relu: bool,
) -> None:
    cpu = torch.device("cpu")
    bow_csr_tensor = _make_test_csr_tensor()
    emb_layer, dense_layer = _make_test_layers(cpu)
    tiers = (EmbeddingTierSpec(vocab_size=6, embedding_dim=4, num_shards=1),)
    module = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[emb_layer.clone()],
        dense_layers=[dense_layer.clone()],
        _legacy_embedding_relu=legacy_relu,
    )

    output = module(shard_csr(bow_csr_tensor))
    reference = _reference_forward(
        bow_csr_tensor, [emb_layer], [dense_layer], tiers, embedding_relu=legacy_relu
    )
    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-6)


def test_sparse_to_dense_torch_module_gradients_match_reference_on_cpu() -> None:
    cpu = torch.device("cpu")
    bow_csr_tensor = _make_test_csr_tensor()
    emb_raw, dense_raw = _make_test_layers(cpu)
    tiers = (EmbeddingTierSpec(vocab_size=6, embedding_dim=4, num_shards=1),)
    ref_emb = torch.nn.Parameter(emb_raw.clone())
    ref_dense = torch.nn.Parameter(dense_raw.clone())

    module = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[emb_raw.clone()],
        dense_layers=[dense_raw.clone()],
    )
    target = torch.tensor(
        [
            [0.2, -0.1, 0.4],
            [-0.3, 0.6, 0.1],
            [0.5, 0.2, -0.4],
            [0.1, -0.5, 0.3],
        ],
        dtype=torch.float32,
        device=cpu,
    )

    (module(shard_csr(bow_csr_tensor)) * target).sum().backward()
    (
        _reference_forward(bow_csr_tensor, [ref_emb], [ref_dense], tiers) * target
    ).sum().backward()

    assert isinstance(module.embedding_bag, SparseTieredEmbeddingBag)
    bag_grad = module.embedding_bag.tier_weights[0].grad
    dense_grad = module.dense_layers[0].grad
    assert bag_grad is not None and ref_emb.grad is not None
    assert dense_grad is not None and ref_dense.grad is not None
    torch.testing.assert_close(bag_grad.T, ref_emb.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(dense_grad, ref_dense.grad, rtol=1e-5, atol=1e-6)


def test_sharded_sparse_to_dense_matches_block_sparse_reference_and_gradients() -> None:
    # Include an empty document row to cover empty per-shard bags.
    dense_input = np.array(
        [
            [0.5, 0.0, 1.0, 0.0, 0.0, 0.2, 0.4],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.5, 0.0, 0.8, 0.7, 0.0, 0.0],
            [0.3, 0.4, 0.0, 2.0, 1.2, 0.6, 0.1],
        ],
        dtype=np.float32,
    )
    csr = csr_matrix_to_torch(sp.csr_matrix(dense_input))
    tiers = (EmbeddingTierSpec(vocab_size=7, embedding_dim=2, num_shards=3),)
    embedding_layer = torch.randn(2, 7, dtype=torch.float32)
    dense_layer = torch.randn(4, 6, dtype=torch.float32)
    ref_embedding = torch.nn.Parameter(embedding_layer.clone())
    ref_dense = torch.nn.Parameter(dense_layer.clone())

    module = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[embedding_layer.clone()],
        dense_layers=[dense_layer.clone()],
    )
    assert module.embedding_tiers == tiers

    sharded = shard_csr(csr, 3)
    out = module(sharded)
    ref_out = _reference_forward(csr, [ref_embedding], [ref_dense], tiers)
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)

    target = torch.randn_like(out)
    (out * target).sum().backward()
    (ref_out * target).sum().backward()
    assert isinstance(module.embedding_bag, SparseTieredEmbeddingBag)
    bag_grad = module.embedding_bag.tier_weights[0].grad
    assert bag_grad is not None and ref_embedding.grad is not None
    assert module.dense_layers[0].grad is not None and ref_dense.grad is not None
    torch.testing.assert_close(bag_grad.T, ref_embedding.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        module.dense_layers[0].grad, ref_dense.grad, rtol=1e-5, atol=1e-6
    )


def test_sparse_to_dense_network_rejects_missing_dense_layer() -> None:
    tiers = (EmbeddingTierSpec(vocab_size=6, embedding_dim=3, num_shards=1),)
    with pytest.raises(ValueError, match="at least one dense layer"):
        SparseToDenseNetwork(
            embedding_tiers=tiers,
            tier_layers=[np.ones((3, 6), dtype=np.float32)],
            dense_layers=[],
        )


def test_tiered_sparse_to_dense_matches_block_sparse_reference_and_gradients() -> None:
    tiers = (
        EmbeddingTierSpec(3, 4, 2),  # cols 9..11 -> 8d
        EmbeddingTierSpec(4, 3, 3),  # cols 5..8  -> 9d
        EmbeddingTierSpec(5, 2, 1),  # cols 0..4  -> 2d
    )
    assert tier_index_ranges(tiers) == ((9, 12), (5, 9), (0, 5))

    dense_input = np.array(
        [
            [0.0, 0.5, 0.0, 1.2, 0.0, 0.7, 0.0, 0.3, 0.0, 2.0, 0.4, 0.9],
            [0.0] * 12,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.8],
            [1.1, 0.2, 0.0, 0.0, 0.6, 0.0, 0.9, 1.3, 0.4, 0.0, 1.7, 0.0],
        ],
        dtype=np.float32,
    )
    csr = csr_matrix_to_torch(sp.csr_matrix(dense_input))
    g = torch.Generator().manual_seed(123)
    tier_layers = [
        torch.randn(s.embedding_dim, s.vocab_size, generator=g) for s in tiers
    ]
    d0 = sum(s.output_dim for s in tiers)
    mlp1, mlp2 = torch.randn(10, d0, generator=g), torch.randn(5, 10, generator=g)

    module = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[tl.clone() for tl in tier_layers],
        dense_layers=[mlp1.clone(), mlp2.clone()],
    )
    assert module.embedding_tiers == tiers
    sharded = module.shard_csr(csr)
    assert sharded.to("meta").device.type == "meta"
    out = module(sharded)

    ref_tier_params = [torch.nn.Parameter(tl.detach().clone()) for tl in tier_layers]
    ref_mlp1, ref_mlp2 = (
        torch.nn.Parameter(mlp1.clone()),
        torch.nn.Parameter(mlp2.clone()),
    )
    ref_out = _reference_forward(csr, ref_tier_params, [ref_mlp1, ref_mlp2], tiers)
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)

    target = torch.randn_like(out)
    (out * target).sum().backward()
    (ref_out * target).sum().backward()
    assert isinstance(module.embedding_bag, SparseTieredEmbeddingBag)
    for w_param, ref_p in zip(
        module.embedding_bag.tier_weights, ref_tier_params, strict=True
    ):
        assert w_param.grad is not None and ref_p.grad is not None
        torch.testing.assert_close(w_param.grad.T, ref_p.grad, rtol=1e-5, atol=1e-6)
    assert module.dense_layers[0].grad is not None and ref_mlp1.grad is not None
    torch.testing.assert_close(
        module.dense_layers[0].grad, ref_mlp1.grad, rtol=1e-5, atol=1e-6
    )

    # Equal-dim unsharded tiers sum identically to a single unsharded bag.
    full_w0 = torch.randn(4, 12, dtype=torch.float32)
    eq_tiers = (EmbeddingTierSpec(5, 4, 1), EmbeddingTierSpec(7, 4, 1))
    tiered_eq = SparseToDenseNetwork(
        embedding_tiers=eq_tiers,
        tier_layers=[full_w0[:, 7:12], full_w0[:, 0:7]],
        dense_layers=[torch.eye(8)],
    )
    single_eq = SparseToDenseNetwork(
        embedding_tiers=(EmbeddingTierSpec(12, 4, 1),),
        tier_layers=[full_w0],
        dense_layers=[torch.eye(4)],
    )
    bag_t = tiered_eq.embedding_bag(tiered_eq.shard_csr(csr))
    torch.testing.assert_close(
        bag_t[:, :4] + bag_t[:, 4:],
        single_eq.embedding_bag(single_eq.shard_csr(csr)),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_tiered_sparse_to_dense_matches_cpu_on_cuda() -> None:
    tiers = (
        EmbeddingTierSpec(vocab_size=3, embedding_dim=4, num_shards=2),
        EmbeddingTierSpec(vocab_size=3, embedding_dim=2, num_shards=2),
    )
    csr_cpu = _make_test_csr_tensor()
    t0 = torch.randn(4, 3)
    t1 = torch.randn(2, 3)
    d1 = torch.randn(5, 12)
    cpu_net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[t0.clone(), t1.clone()],
        dense_layers=[d1.clone()],
    )
    cuda_net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[t0.clone(), t1.clone()],
        dense_layers=[d1.clone()],
    ).to("cuda")

    out_cpu = cpu_net(cpu_net.shard_csr(csr_cpu))
    out_cuda = cuda_net(cpu_net.shard_csr(csr_cpu).to("cuda")).cpu()
    torch.testing.assert_close(out_cuda, out_cpu, rtol=1e-5, atol=1e-6)


def test_sparse_to_dense_zero_output_maps_to_uniform_unit_vector() -> None:
    tiers = (EmbeddingTierSpec(vocab_size=6, embedding_dim=4, num_shards=1),)
    net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[torch.zeros(4, 6, dtype=torch.float32)],
        dense_layers=[torch.zeros(4, 4, dtype=torch.float32)],
    )
    out = net(net.shard_csr(_make_test_csr_tensor()))
    torch.testing.assert_close(out, torch.full((4, 4), 0.5, dtype=torch.float32))
    torch.testing.assert_close(torch.linalg.vector_norm(out, dim=-1), torch.ones(4))


def test_quantize_rows_asymmetric_u8_handles_edge_cases() -> None:
    from luxical.quantization import (
        dequantize_rows_asymmetric_u8,
        quantize_rows_asymmetric_u8,
    )

    gen = torch.Generator().manual_seed(42)
    w = torch.randn(32, 64, generator=gen, dtype=torch.float32)
    # Zero row, constant negative row, constant positive row, skewed positive row.
    w[0].zero_()
    w[1].fill_(-3.25)
    w[2].fill_(7.5)
    w[3] = torch.rand(64, generator=gen) * 2.0 + 5.0

    qw, scales, biases = quantize_rows_asymmetric_u8(w)
    assert qw.dtype == torch.uint8
    assert scales.dtype == torch.float32
    assert biases.dtype == torch.float32

    recon = dequantize_rows_asymmetric_u8(qw, scales, biases)
    torch.testing.assert_close(recon[0], w[0], atol=0.0, rtol=0.0)
    torch.testing.assert_close(recon[1], w[1], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(recon[2], w[2], atol=1e-6, rtol=0.0)
    max_step = (w.amax(dim=1) - w.amin(dim=1)) / 255.0
    row_max_err = (recon - w).abs().amax(dim=1)
    assert torch.all(row_max_err <= 0.501 * max_step + 1e-6)


def test_quantized_u8_embedding_bag_matches_f32_multi_tier_and_dequantize() -> None:
    gen = torch.Generator().manual_seed(123)
    tiers = (
        EmbeddingTierSpec(vocab_size=24, embedding_dim=48, num_shards=2),
        EmbeddingTierSpec(vocab_size=40, embedding_dim=32, num_shards=3),
    )
    total_vocab = sum(t.vocab_size for t in tiers)
    d0 = sum(t.output_dim for t in tiers)
    t0 = torch.randn(48, 24, generator=gen)
    t1 = torch.randn(32, 40, generator=gen)
    t1[:, 0] = 0.0  # zero row
    d1 = torch.randn(64, d0, generator=gen)
    d2 = torch.randn(32, 64, generator=gen)

    # Sparse batch including an empty document row.
    rng = np.random.default_rng(7)
    dense = rng.uniform(0.0, 1.0, size=(16, total_vocab)).astype(np.float32)
    dense *= (rng.uniform(0.0, 1.0, size=(16, total_vocab)) < 0.25).astype(np.float32)
    dense[5, :] = 0.0
    csr = csr_matrix_to_torch(sp.csr_matrix(dense))

    f32_net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[t0.clone(), t1.clone()],
        dense_layers=[d1.clone(), d2.clone()],
    )
    u8_net = f32_net.with_quantized_embedding_bag()
    assert u8_net.embedding_bag.is_quantized
    assert not u8_net.training

    batch = f32_net.shard_csr(csr)
    out_f32 = f32_net(batch)
    out_u8 = u8_net(batch)
    assert out_u8.shape == out_f32.shape
    cosines = F.cosine_similarity(out_f32, out_u8, dim=-1)
    assert float(cosines.detach().min()) > 0.9995

    # Verify Rust CPU kernel matches standard F.embedding_bag on dequantized weights.
    deq_net = u8_net.with_dequantized_embedding_bag()
    assert not deq_net.embedding_bag.is_quantized
    torch.testing.assert_close(
        u8_net.embedding_bag(batch),
        deq_net.embedding_bag(batch),
        rtol=1e-5,
        atol=1e-5,
    )
    deq_net.train(True)
    assert deq_net.training

    # Quantized bag is inference-only.
    with pytest.raises(RuntimeError, match="inference-only"):
        u8_net.train(True)

    tb0 = batch.tiers[0]
    grad_batch = type(batch)(
        batch_size=batch.batch_size,
        vocab_size=batch.vocab_size,
        tiers=(
            type(tb0)(
                vocab_size=tb0.vocab_size,
                num_shards=tb0.num_shards,
                offsets=tb0.offsets,
                indices=tb0.indices,
                values=tb0.values.clone().requires_grad_(True),
            ),
            batch.tiers[1],
        ),
    )
    with pytest.raises(RuntimeError, match="autograd"):
        u8_net(grad_batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_quantized_u8_embedding_bag_triton_matches_cpu_on_cuda() -> None:
    gen = torch.Generator().manual_seed(99)
    tiers = (
        EmbeddingTierSpec(vocab_size=24, embedding_dim=48, num_shards=2),
        EmbeddingTierSpec(vocab_size=40, embedding_dim=32, num_shards=2),
    )
    t0 = torch.randn(48, 24, generator=gen)
    t1 = torch.randn(32, 40, generator=gen)
    d1 = torch.randn(16, 48 * 2 + 32 * 2, generator=gen)
    rng = np.random.default_rng(11)
    dense = rng.uniform(0.0, 1.0, size=(12, 64)).astype(np.float32)
    dense *= (rng.uniform(0.0, 1.0, size=(12, 64)) < 0.3).astype(np.float32)
    dense[3, :] = 0.0
    csr = csr_matrix_to_torch(sp.csr_matrix(dense))

    cpu_net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[t0.clone(), t1.clone()],
        dense_layers=[d1.clone()],
        embedding_bag_dtype=torch.uint8,
    )
    cuda_net = SparseToDenseNetwork(
        embedding_tiers=tiers,
        tier_layers=[t0.clone(), t1.clone()],
        dense_layers=[d1.clone()],
        embedding_bag_dtype=torch.uint8,
    ).to("cuda")

    batch_cpu = cpu_net.shard_csr(csr)
    out_cpu = cpu_net(batch_cpu)
    out_cuda = cuda_net(batch_cpu.to("cuda")).cpu()
    torch.testing.assert_close(out_cuda, out_cpu, rtol=1e-4, atol=1e-5)
