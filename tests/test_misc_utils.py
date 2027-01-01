from __future__ import annotations

import math

import numpy as np
import numpy.testing as npt
import pyarrow as pa
import scipy.sparse as sp
import torch

from luxical.misc_utils import (
    csr_matrix_from_torch,
    csr_matrix_to_torch,
    l2_normalize,
    normalize_inplace,
    numpy_ndarray_to_pyarrow_fixed_size_list_array,
    pyarrow_fixed_size_list_array_to_numpy_ndarray,
)
from luxical.quantization import (
    dequantize_8bit_uniform_scalar_quantized,
    fast_8bit_uniform_scalar_quantize,
)


def _make_test_csr_matrix() -> sp.csr_matrix:
    dense = np.array(
        [
            [0.5, 0.0, 1.0, 0.0, 0.0, 0.2],
            [0.0, 1.5, 0.0, 0.0, 0.7, 0.0],
            [0.3, 0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.4, 0.0, 0.0, 1.2, 0.6],
        ],
        dtype=np.float32,
    )
    return sp.csr_matrix(dense)


def test_numpy_to_pyarrow_roundtrip() -> None:
    """Test round-trip conversion: numpy -> pyarrow -> numpy."""
    original = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    pa_array = numpy_ndarray_to_pyarrow_fixed_size_list_array(original)
    result = pyarrow_fixed_size_list_array_to_numpy_ndarray(pa_array)

    assert np.allclose(original, result)
    assert original.shape == result.shape
    assert original.dtype == result.dtype


def test_numpy_to_pyarrow_roundtrip_different_shapes() -> None:
    """Test round-trip with different array shapes."""
    test_cases = [
        np.array([[1.0, 2.0]], dtype=np.float32),
        np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32),
        np.array([[1.0], [2.0], [3.0]], dtype=np.float32),
        np.random.randn(10, 128).astype(np.float32),
        np.random.randn(100, 64).astype(np.float32),
    ]

    for original in test_cases:
        pa_array = numpy_ndarray_to_pyarrow_fixed_size_list_array(original)
        result = pyarrow_fixed_size_list_array_to_numpy_ndarray(pa_array)

        assert np.allclose(original, result), f"Failed for shape {original.shape}"
        assert original.shape == result.shape
        assert original.dtype == result.dtype


def test_numpy_to_pyarrow_roundtrip_chunked_array() -> None:
    """Test round-trip with ChunkedArray input."""
    original = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    pa_array = numpy_ndarray_to_pyarrow_fixed_size_list_array(original)
    chunked = pa.chunked_array([pa_array])

    result = pyarrow_fixed_size_list_array_to_numpy_ndarray(chunked)

    assert np.allclose(original, result)
    assert original.shape == result.shape
    assert original.dtype == result.dtype


def test_numpy_to_pyarrow_roundtrip_different_dtypes() -> None:
    """Test round-trip with different numpy dtypes."""
    test_cases = [
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32),
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64),
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64),
    ]

    for original in test_cases:
        pa_array = numpy_ndarray_to_pyarrow_fixed_size_list_array(original)
        result = pyarrow_fixed_size_list_array_to_numpy_ndarray(pa_array)

        assert np.allclose(original, result), f"Failed for dtype {original.dtype}"
        assert original.shape == result.shape


def test_roundtrip_csr_matrix_to_tensor() -> None:
    csr_matrix = _make_test_csr_matrix()
    bow_csr_tensor = csr_matrix_to_torch(csr_matrix).to(device=torch.device("cpu"))
    roundtrip = csr_matrix_from_torch(bow_csr_tensor)
    npt.assert_allclose(csr_matrix.data, roundtrip.data)
    npt.assert_allclose(csr_matrix.indices, roundtrip.indices)
    npt.assert_allclose(csr_matrix.indptr, roundtrip.indptr)


def test_empty_arrow_fixed_size_list_to_numpy() -> None:
    empty = numpy_ndarray_to_pyarrow_fixed_size_list_array(
        np.empty((0, 16), dtype=np.float32)
    )
    assert pyarrow_fixed_size_list_array_to_numpy_ndarray(empty).shape == (0, 16)
    assert pyarrow_fixed_size_list_array_to_numpy_ndarray(
        pa.chunked_array([empty])
    ).shape == (0, 16)


def test_l2_normalize_maps_zero_norm_to_uniform_unit_vector() -> None:
    tensor = torch.tensor(
        [[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1e-20, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    normalized = l2_normalize(tensor, dim=-1)
    expected = torch.tensor(
        [
            [0.6, 0.8, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(normalized, expected)
    torch.testing.assert_close(
        torch.linalg.vector_norm(normalized, dim=-1), torch.ones(3)
    )

    weights = torch.arange(1, 13, dtype=torch.float32).view(3, 4)
    (normalized * weights).sum().backward()
    assert tensor.grad is not None
    assert torch.isfinite(tensor.grad).all()
    torch.testing.assert_close(tensor.grad[1], torch.zeros(4))
    torch.testing.assert_close(tensor.grad[2], torch.zeros(4))


def test_normalize_inplace_maps_zero_rows_to_uniform_unit_vector() -> None:
    matrix = np.array(
        [[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    assert normalize_inplace(matrix) == 1
    uniform = np.float32(1.0 / math.sqrt(3))
    npt.assert_allclose(
        matrix,
        np.array([[0.6, 0.8, 0.0], [uniform, uniform, uniform]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    npt.assert_allclose(np.linalg.norm(matrix, axis=1), np.ones(2), atol=1e-6)


def test_fast_8bit_uniform_scalar_quantize_matches_reference() -> None:
    rng = np.random.default_rng(42)
    # Exercise both serial (small) and Rayon parallel (>= 32K elements) paths plus clamping.
    for shape in [(0, 8), (5, 7), (512, 128)]:
        emb = rng.uniform(-1.2, 1.2, size=shape).astype(np.float32)
        limit = 0.5
        got = fast_8bit_uniform_scalar_quantize(emb, limit)
        bin_width = 2.0 * limit / 255.0
        expected = np.rint(
            np.clip(emb.astype(np.float64) + limit, 0.0, 2.0 * limit) / bin_width
        ).astype(np.uint8)
        assert got.dtype == np.uint8
        assert got.shape == shape
        npt.assert_array_equal(got, expected)

    deq = dequantize_8bit_uniform_scalar_quantized(
        fast_8bit_uniform_scalar_quantize(
            np.array([[-0.5, 0.0, 0.5]], dtype=np.float32), 0.5
        ),
        0.5,
    )
    npt.assert_allclose(deq, np.array([[-0.5, 0.0, 0.5]], dtype=np.float32), atol=0.005)
