from __future__ import annotations

import shutil
from pathlib import Path

import fsspec
import obstore
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import luxical.dataset_abstractions as ds_mod
from luxical.dataset_abstractions import (
    ManyParquetFileDataset,
    iter_staged_file_tuples,
)


def _write_shard(path: Path, rows: list[int], extra: list[str] | None = None) -> None:
    cols: dict[str, object] = {"x": rows}
    if extra is not None:
        cols["text"] = extra
    pq.write_table(pa.table(cols), path)


def test_local_dataset_row_counts_columns_and_deterministic_shuffle(
    tmp_path: Path,
) -> None:
    shards = [tmp_path / f"shard_{i}.parquet" for i in range(3)]
    _write_shard(shards[0], [0, 1], ["a", "b"])
    _write_shard(shards[1], [2, 3, 4], ["c", "d", "e"])
    _write_shard(shards[2], [5], ["f"])

    ds = ManyParquetFileDataset(shards)
    assert ds.row_counts == [2, 3, 1]
    assert len(ds) == 6

    # Local paths are yielded directly without copying.
    staged = list(ds.iter_staged_files())
    assert [local for _, local in staged] == shards

    # Column projection and batch streaming.
    batches = list(ds.stream_record_batches(max_batch_size=2, columns=["text"]))
    assert all(b.schema.names == ["text"] for b in batches)
    assert [v for b in batches for v in b.column("text").to_pylist()] == [
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
    ]

    # Deterministic shuffling.
    s1 = [local for _, local in ds.iter_staged_files(shuffle_files_with_seed=7)]
    s2 = [local for _, local in ds.iter_staged_files(shuffle_files_with_seed=7)]
    assert s1 == s2
    assert set(s1) == set(shards)


def test_count_rows_false_skips_metadata_and_guards_len(tmp_path: Path) -> None:
    shard = tmp_path / "only.parquet"
    _write_shard(shard, [1, 2, 3])
    ds = ManyParquetFileDataset([shard], count_rows=False)
    assert ds.row_counts == []
    with pytest.raises(RuntimeError, match="count_rows=False"):
        len(ds)
    assert list(ds.iter_staged_files()) == [(str(shard), shard)]


def test_remote_memory_staging_cleans_up_temp_files_and_supports_custom_downloader(
    tmp_path: Path,
) -> None:
    fs = fsspec.filesystem("memory")
    uris: list[str] = []
    for i, vals in enumerate(([10, 11], [20, 21, 22], [30])):
        local = tmp_path / f"src_{i}.parquet"
        _write_shard(local, list(vals))
        uri = f"memory://luxical_test_ds_{tmp_path.name}/s{i}.parquet"
        with open(local, "rb") as src, fs.open(uri, "wb") as dst:
            shutil.copyfileobj(src, dst)
        uris.append(uri)

    ds = ManyParquetFileDataset(uris)
    assert ds.row_counts == [2, 3, 1]
    assert len(ds) == 6

    seen_locals: list[Path] = []
    for src, local in ds.iter_staged_files(prefetch=1):
        assert src in uris
        assert local.exists()
        seen_locals.append(local)
    # Every staged shard must be unlinked once the caller advances.
    assert all(not p.exists() for p in seen_locals)

    # Custom download_file hook is invoked instead of default downloader.
    calls: list[str] = []

    def custom_download(src: str, dst: str) -> None:
        calls.append(src)
        with fs.open(src, "rb") as r, open(dst, "wb") as w:
            shutil.copyfileobj(r, w)

    ds_custom = ManyParquetFileDataset(uris, download_file=custom_download)
    vals_out = [
        v
        for b in ds_custom.stream_record_batches(max_batch_size=2, prefetch=1)
        for v in b.column("x").to_pylist()
    ]
    assert vals_out == [10, 11, 20, 21, 22, 30]
    assert calls == uris


def test_iter_staged_file_tuples_aligned_pairs_validation_and_early_exit(
    tmp_path: Path,
) -> None:
    fs = fsspec.filesystem("memory")
    doc_uris: list[str] = []
    emb_uris: list[str] = []
    for i, vals in enumerate(([1, 2], [3, 4, 5], [6])):
        d_local = tmp_path / f"doc_{i}.parquet"
        e_local = tmp_path / f"emb_{i}.parquet"
        _write_shard(d_local, list(vals))
        _write_shard(e_local, [v * 10 for v in vals])
        d_uri = f"memory://luxical_pair_{tmp_path.name}/doc_{i}.parquet"
        e_uri = f"memory://luxical_pair_{tmp_path.name}/emb_{i}.parquet"
        with open(d_local, "rb") as r, fs.open(d_uri, "wb") as w:
            shutil.copyfileobj(r, w)
        with open(e_local, "rb") as r, fs.open(e_uri, "wb") as w:
            shutil.copyfileobj(r, w)
        doc_uris.append(d_uri)
        emb_uris.append(e_uri)

    ds_docs = ManyParquetFileDataset(doc_uris)
    ds_emb = ManyParquetFileDataset(emb_uris)

    pairs: list[tuple[list[int], list[int]]] = []
    staged_paths: list[Path] = []
    for d_path, e_path in iter_staged_file_tuples(
        ds_docs, ds_emb, shuffle_files_with_seed=42, prefetch=1
    ):
        staged_paths.extend([d_path, e_path])
        d_vals = pq.read_table(d_path).column("x").to_pylist()
        e_vals = pq.read_table(e_path).column("x").to_pylist()
        assert e_vals == [v * 10 for v in d_vals]
        pairs.append((d_vals, e_vals))
    assert len(pairs) == 3
    assert all(not p.exists() for p in staged_paths)

    # Early break cleans up staged files cleanly.
    first_d: Path | None = None
    first_e: Path | None = None
    for d_path, e_path in iter_staged_file_tuples(ds_docs, ds_emb, prefetch=1):
        first_d, first_e = d_path, e_path
        assert first_d.exists() and first_e.exists()
        break
    assert first_d is not None and first_e is not None
    assert not first_d.exists() and not first_e.exists()

    # Mismatched row counts raise ValueError.
    bad_local = tmp_path / "bad.parquet"
    _write_shard(bad_local, [1, 2, 3, 4])
    ds_bad = ManyParquetFileDataset([bad_local, bad_local, bad_local])
    with pytest.raises(ValueError, match="row counts differ"):
        list(iter_staged_file_tuples(ds_docs, ds_bad))


def test_obstore_suffix_footer_read_and_streaming_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shard = tmp_path / "footer.parquet"
    _write_shard(shard, [1, 2, 3, 4, 5])
    store = obstore.store.from_url(f"file://{tmp_path}")
    monkeypatch.setattr(
        ds_mod,
        "_resolve_obstore",
        lambda _uri: (obstore, store, "footer.parquet"),
    )

    # Single-RPC footer read + obstore streaming download end to end.
    ds = ManyParquetFileDataset(["s3://fake-bucket/footer.parquet"])
    assert ds.row_counts == [5]
    vals = [
        v
        for b in ds.stream_record_batches(max_batch_size=2)
        for v in b.column("x").to_pylist()
    ]
    assert vals == [1, 2, 3, 4, 5]

    # Force the 2-RPC fallback when the initial suffix prefetch is smaller than the footer.
    monkeypatch.setattr(ds_mod, "DEFAULT_FOOTER_PREFETCH_BYTES", 16)
    ds_small_prefetch = ManyParquetFileDataset(["s3://fake-bucket/footer.parquet"])
    assert ds_small_prefetch.row_counts == [5]
