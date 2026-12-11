"""Miscellaneous utilities for the Luxical project."""

from contextlib import contextmanager
import logging
import math
from pathlib import Path
from typing import IO, Any, Generator, Iterable, Literal, cast

import fsspec
import numba
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)


@contextmanager
def open_binary_path(
    path: Path | str, mode: Literal["rb", "wb"]
) -> Generator[IO[bytes], None, None]:
    """Open a local or remote path for binary reads or writes.

    Local filesystem paths are resolved with ``Path.resolve()`` before opening.
    Paths containing a URL scheme are delegated to ``fsspec.open()``, which lets
    callers work with remote backends like S3 using the same ``Path | str`` API.
    """
    path_str = str(path)
    if "://" in path_str:
        with fsspec.open(path_str, mode) as f:
            yield cast(IO[bytes], f)
        return

    with Path(path_str).resolve().open(mode) as f:
        yield f


@contextmanager
def open_text_path(
    path: Path | str, mode: Literal["r", "w"]
) -> Generator[IO[str], None, None]:
    """Open a local or remote path for text reads or writes."""
    path_str = str(path)
    if "://" in path_str:
        with fsspec.open(path_str, mode) as f:
            yield cast(IO[str], f)
        return

    with Path(path_str).resolve().open(mode) as f:
        yield f


def find_project_root(marker: str = ".git") -> Path:
    """Finds the project root directory by searching for a marker file or directory."""
    current_path = Path.cwd().resolve()
    for parent in [current_path] + list(current_path.parents):
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(f"Could not find project root from {current_path}")


@numba.njit(error_model="numpy", parallel=True)
def fast_8bit_uniform_scalar_quantize(
    emb_matrix: NDArray[np.float32], limit: float
) -> NDArray[np.uint8]:
    num_row, num_col = emb_matrix.shape
    assert limit > 0
    out = np.empty((num_row, num_col), dtype=np.uint8)
    bin_width = 2 * limit / 255
    for i in numba.prange(num_row):
        for j in range(num_col):
            out[i, j] = round(
                max(0, min(2 * limit, limit + emb_matrix[i, j])) / bin_width
            )
    return out


def dequantize_8bit_uniform_scalar_quantized(
    emb_quantized: NDArray[np.uint8], limit: float
) -> NDArray[np.float32]:
    assert limit > 0
    bin_width = 2 * limit / 255
    return -np.float32(limit) + np.float32(bin_width) * emb_quantized


def stream_id_text_pairs_from_parquet(
    in_paths: list[Path],
    chunk_size: int,
    id_column_name: str,
    text_column_name: str,
) -> Iterable[tuple[pa.StringArray, pa.StringArray]]:
    """Streams (id, text) pairs from a list of Parquet files."""
    logger.info(f"Streaming from {len(in_paths)} Parquet files.")
    for in_path in in_paths:
        logger.info(f"Processing file: {in_path}")
        with pq.ParquetFile(in_path) as reader:
            for chunk in reader.iter_batches(batch_size=chunk_size):
                yield chunk[id_column_name], chunk[text_column_name]


def numpy_ndarray_to_pyarrow_fixed_size_list_array(
    ndarray: NDArray[Any],
) -> pa.FixedSizeListArray:
    return pa.FixedSizeListArray.from_arrays(
        np.ascontiguousarray(ndarray).ravel(),
        list_size=ndarray.shape[1],
    )


def pyarrow_fixed_size_list_array_to_numpy_ndarray(
    pa_array: pa.ChunkedArray | pa.FixedSizeListArray,
) -> NDArray[Any]:
    combined = (
        pa_array.combine_chunks() if isinstance(pa_array, pa.ChunkedArray) else pa_array
    )
    if not pa.types.is_fixed_size_list(combined.type):
        raise TypeError(f"Expected FixedSizeListArray, got {combined.type}.")
    embed_dim = int(combined.type.list_size)
    flat = combined.flatten().to_numpy(zero_copy_only=False)
    return cast(NDArray[Any], flat.reshape(len(combined), embed_dim))


def gini_score(y_true: NDArray[np.bool_], y_score: NDArray[np.float32]) -> float:
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        raise ImportError(
            "Sklearn is not installed, please install `luxical[sklearn]` to use this function."
        )

    auc = float(roc_auc_score(y_true, y_score))
    return 2 * auc - 1


def l2_normalize(
    tensor: torch.Tensor, dim: int = -1, eps: float = 1e-12
) -> torch.Tensor:
    """L2-normalize ``tensor`` along ``dim``, mapping zero-norm slices to the uniform unit vector."""
    dim_size = tensor.shape[dim]
    if dim_size == 0:
        return tensor
    effective_eps = max(eps, float(torch.finfo(tensor.dtype).tiny))
    norms = torch.linalg.vector_norm(tensor, dim=dim, keepdim=True)
    normalized = tensor / norms.clamp_min(effective_eps)
    uniform = tensor.new_full((), 1.0 / math.sqrt(dim_size))
    return torch.where(norms > effective_eps, normalized, uniform)


def normalize_inplace(
    matrix: NDArray[np.float32] | NDArray[np.float64], eps: float = 1e-12
) -> int:
    """L2-normalize rows of ``matrix`` in place, mapping zero-norm rows to the uniform unit vector.

    Returns the number of zero-norm rows replaced.
    """
    assert matrix.ndim == 2
    if matrix.shape[1] == 0:
        return 0
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    zero_mask = norms.squeeze(axis=1) <= eps
    n_zero = int(zero_mask.sum())
    if n_zero > 0:
        matrix[zero_mask] = matrix.dtype.type(1.0 / math.sqrt(matrix.shape[1]))
        norms[zero_mask] = 1.0
    np.divide(matrix, norms, out=matrix)
    return n_zero


def relu_inplace(matrix: NDArray[np.float32]) -> None:
    assert matrix.ndim == 2
    np.maximum(matrix, 0, out=matrix)


def csr_matrix_from_torch(tensor: torch.Tensor) -> csr_matrix:
    """Convert a PyTorch sparse CSR tensor to a SciPy CSR matrix."""
    if not tensor.is_sparse_csr:
        raise ValueError("Input tensor must be in sparse CSR format.")
    crow_indices = tensor.crow_indices().cpu().numpy()
    col_indices = tensor.col_indices().cpu().numpy()
    values = tensor.values().cpu().numpy()
    return sp.csr_matrix((values, col_indices, crow_indices), shape=tensor.shape)


def csr_matrix_to_torch(sparse_matrix: csr_matrix) -> torch.Tensor:
    """Convert a SciPy CSR matrix to a PyTorch sparse CSR tensor."""
    if not sp.isspmatrix_csr(sparse_matrix):
        raise ValueError("Input matrix must be a SciPy CSR matrix.")
    return torch.sparse_csr_tensor(
        crow_indices=torch.from_numpy(sparse_matrix.indptr),
        col_indices=torch.from_numpy(sparse_matrix.indices),
        values=torch.from_numpy(sparse_matrix.data),
        size=sparse_matrix.shape,
    )
