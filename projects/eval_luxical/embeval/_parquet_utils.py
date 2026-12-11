"""Shared parquet and PyArrow table utilities for embedding evaluation."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from luxical.thermal import ThermalEmbeddingLayout, combine_thermal_bands
from numpy.typing import NDArray

ParquetOrTable: TypeAlias = str | Path | pa.Table


def parquet_fspath(parquet: str | Path) -> str:
    """String path/URI for PyArrow and pandas, accepting :class:`pathlib.Path` or strings (e.g. ``s3://``)."""
    return os.fspath(parquet)


def source_label(
    source: ParquetOrTable, default_name: str = "<in-memory pa.Table>"
) -> str:
    return parquet_fspath(source) if isinstance(source, (str, Path)) else default_name


def resolve_schema(
    source: ParquetOrTable, default_name: str = "<in-memory pa.Table>"
) -> tuple[pa.Schema, str]:
    if isinstance(source, (str, Path)):
        p = parquet_fspath(source)
        return read_parquet_schema(p), p
    return source.schema, default_name


def resolve_table(
    source: ParquetOrTable,
    columns: Sequence[str],
    default_name: str = "<in-memory pa.Table>",
) -> tuple[pa.Table, str]:
    if isinstance(source, (str, Path)):
        p = parquet_fspath(source)
        return pq.read_table(p, columns=list(columns)), p
    return source.select(list(columns)), default_name


def _get_schema_field(
    schema: pa.Schema, column_name: str, parquet_url: str
) -> pa.Field:
    column_index = schema.get_field_index(column_name)
    if column_index < 0:
        raise ValueError(f"{parquet_url} is missing required column {column_name!r}.")
    return schema.field(column_index)


def _is_string_type(data_type: pa.DataType) -> bool:
    return pa.types.is_string(data_type) or pa.types.is_large_string(data_type)


def _is_numeric_type(data_type: pa.DataType) -> bool:
    return (
        pa.types.is_integer(data_type)
        or pa.types.is_floating(data_type)
        or pa.types.is_boolean(data_type)
    )


def read_parquet_schema(parquet: str | Path) -> pa.Schema:
    p = parquet_fspath(parquet)
    try:
        return pq.read_schema(p)
    except Exception as error:
        raise ValueError(f"Could not read parquet schema from {p}.") from error


def validate_embedding_column_schema(
    schema: pa.Schema, parquet_url: str, column_name: str = "embedding"
) -> None:
    field = _get_schema_field(schema, column_name, parquet_url)
    if not pa.types.is_fixed_size_list(field.type):
        raise ValueError(
            f"{parquet_url} column {column_name!r} must use a fixed-size list type."
        )
    if not _is_numeric_type(field.type.value_type):
        raise ValueError(
            f"{parquet_url} column {column_name!r} must contain numeric vector values."
        )


def validate_string_list_column_schema(
    schema: pa.Schema, parquet_url: str, column_name: str
) -> None:
    field = _get_schema_field(schema, column_name, parquet_url)
    data_type = field.type
    if not (pa.types.is_list(data_type) or pa.types.is_large_list(data_type)):
        raise ValueError(
            f"{parquet_url} column {column_name!r} must use a variable-length list type."
        )
    if not _is_string_type(data_type.value_type):
        raise ValueError(f"{parquet_url} column {column_name!r} must contain strings.")


def validate_string_column_schema(
    schema: pa.Schema, parquet_url: str, column_name: str
) -> None:
    field = _get_schema_field(schema, column_name, parquet_url)
    if not _is_string_type(field.type):
        raise ValueError(
            f"{parquet_url} column {column_name!r} must use a string type."
        )


def validate_numeric_column_schema(
    schema: pa.Schema, parquet_url: str, column_name: str
) -> None:
    field = _get_schema_field(schema, column_name, parquet_url)
    if not _is_numeric_type(field.type):
        raise ValueError(
            f"{parquet_url} column {column_name!r} must use a numeric type."
        )


def validate_integer_column_schema(
    schema: pa.Schema, parquet_url: str, column_name: str
) -> None:
    field = _get_schema_field(schema, column_name, parquet_url)
    if not pa.types.is_integer(field.type):
        raise ValueError(
            f"{parquet_url} column {column_name!r} must use an integer type."
        )


def pa_vector_column_to_np_matrix(pa_array: pa.ChunkedArray) -> NDArray[np.float32]:
    """Convert a PyArrow fixed-size list column to a numpy float32 matrix."""
    if len(pa_array) == 0:
        raise ValueError("Cannot convert empty parquet column to numpy matrix.")
    combined = pa_array.combine_chunks()
    embed_dim = int(combined.type.list_size)
    res = (
        combined.flatten().to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    )
    return cast(NDArray[np.float32], res.reshape(-1, embed_dim))


def _pa_vector_col(matrix: NDArray[np.float32]) -> pa.FixedSizeListArray:
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(arr.ravel(), list_size=int(arr.shape[1]))


def slice_thermal_band_tables(
    table: pa.Table,
    temperatures: Sequence[float],
    *,
    embedding_column: str = "embedding",
    include_combined: bool = True,
) -> dict[str, pa.Table]:
    """Slice ``table`` into unit-normalized per-band PyArrow tables via :class:`ThermalEmbeddingLayout`."""
    validate_embedding_column_schema(
        table.schema, "<in-memory pa.Table>", embedding_column
    )
    idx = table.schema.get_field_index(embedding_column)
    col = table.column(idx)
    layout = ThermalEmbeddingLayout(tuple(temperatures), int(col.type.list_size))
    emb_t = (
        torch.empty((0, layout.embedding_dim), dtype=torch.float32)
        if table.num_rows == 0
        else torch.from_numpy(pa_vector_column_to_np_matrix(col).copy())
    )
    out = {
        f"band_{b.index}": table.set_column(
            idx, embedding_column, _pa_vector_col(bt.numpy())
        )
        for b, bt in zip(layout.bands, layout.split(emb_t, normalize=True), strict=True)
    }
    if include_combined:
        combined = (
            combine_thermal_bands(emb_t, layout.num_bands).numpy()
            if table.num_rows
            else emb_t.numpy()
        )
        out["combined"] = table.set_column(
            idx, embedding_column, _pa_vector_col(combined)
        )
    return out
