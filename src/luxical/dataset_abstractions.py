"""Parquet dataset streaming with overlapped object-store staging."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from luxical.misc_utils import open_binary_path

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 4096
DEFAULT_METADATA_WORKERS = 16
DEFAULT_PREFETCH_SHARDS = 1
DEFAULT_DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024

_OBJECT_STORE_SCHEMES = frozenset(
    {"s3", "s3a", "gs", "gcs", "az", "abfs", "abfss", "http", "https"}
)
_OBSTORE_CACHE_LOCK = threading.Lock()
_OBSTORE_CACHE: dict[str, Any] = {}


def _load_obstore() -> Any | None:
    try:
        import obstore
    except ImportError:
        return None
    return obstore


def _split_object_store_uri(uri: str) -> tuple[str, str] | None:
    parsed = urlsplit(uri)
    scheme = parsed.scheme.lower()
    if scheme not in _OBJECT_STORE_SCHEMES or not parsed.netloc:
        return None
    return f"{scheme}://{parsed.netloc}", parsed.path.lstrip("/")


def _is_local_path(path: str) -> bool:
    return urlsplit(path).scheme.lower() in ("", "file")


def _local_path_from_uri(path: str) -> Path:
    parsed = urlsplit(path)
    if parsed.scheme.lower() == "file":
        return Path(unquote(parsed.path))
    return Path(path)


def _get_obstore(bucket_url: str) -> Any:
    with _OBSTORE_CACHE_LOCK:
        store = _OBSTORE_CACHE.get(bucket_url)
        if store is None:
            obstore = _load_obstore()
            if obstore is None:
                raise RuntimeError("obstore is not installed.")
            store = obstore.store.from_url(bucket_url)
            _OBSTORE_CACHE[bucket_url] = store
        return store


class _ObstoreSeekableFile(io.RawIOBase):
    """Minimal seekable range-reader for Parquet footer inspection via ``obstore``."""

    def __init__(self, obstore_mod: Any, store: Any, key: str) -> None:
        self._obstore = obstore_mod
        self._store = store
        self._key = key
        self._size = int(obstore_mod.head(store, key)["size"])
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if self._pos < 0:
            raise ValueError(f"Negative seek position: {self._pos}")
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        end = (
            self._size
            if size is None or size < 0
            else min(self._size, self._pos + size)
        )
        data = bytes(
            self._obstore.get_range(self._store, self._key, start=self._pos, end=end)
        )
        self._pos += len(data)
        return data


def _read_parquet_num_rows(path: str) -> int:
    if _is_local_path(path):
        with pq.ParquetFile(_local_path_from_uri(path)) as pqf:
            return int(pqf.metadata.num_rows)
    split = _split_object_store_uri(path)
    obstore = _load_obstore() if split is not None else None
    if split is not None and obstore is not None:
        bucket_url, key = split
        store = _get_obstore(bucket_url)
        with _ObstoreSeekableFile(obstore, store, key) as reader:
            return int(pq.ParquetFile(reader).metadata.num_rows)
    with open_binary_path(path, "rb") as f:
        return int(pq.ParquetFile(f).metadata.num_rows)


def download_file_to_local(src: str, dst: str) -> int:
    """Copy a remote URI to ``dst`` using ``obstore`` when available, falling back to ``fsspec``."""
    split = _split_object_store_uri(src)
    obstore = _load_obstore() if split is not None else None
    if split is not None and obstore is not None:
        bucket_url, key = split
        store = _get_obstore(bucket_url)
        result = obstore.get(store, key)
        with open(dst, "wb") as dst_file:
            for chunk in result.stream(min_chunk_size=DEFAULT_DOWNLOAD_CHUNK_BYTES):
                dst_file.write(chunk)
        return os.path.getsize(dst)
    with open_binary_path(src, "rb") as src_file, open(dst, "wb") as dst_file:
        shutil.copyfileobj(src_file, dst_file)
    return os.path.getsize(dst)


class ManyParquetFileDataset:
    """A collection of Parquet shards with overlapped staging and streaming reads."""

    def __init__(
        self,
        pq_paths: Sequence[str] | Sequence[Path],
        *,
        download_file: Callable[[str, str], object] | None = None,
        count_rows: bool = True,
        max_workers: int = DEFAULT_METADATA_WORKERS,
    ) -> None:
        if len(pq_paths) == 0:
            raise ValueError("No paths provided to ManyParquetFileDataset")
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")

        self.pq_paths: list[str] = [str(p) for p in pq_paths]
        self.download_file: Callable[[str, str], object] = (
            download_file if download_file is not None else download_file_to_local
        )
        self._log_id = hashlib.sha256(str(self.pq_paths).encode()).hexdigest()[:4]
        self._rows_counted = count_rows
        self.row_counts: list[int] = []

        if count_rows:
            logger.info(
                f"Initializing dataset {self._log_id} from {self.pq_paths[0]}, ..."
            )
            workers = min(max_workers, len(self.pq_paths))
            if workers == 1:
                self.row_counts = [_read_parquet_num_rows(p) for p in self.pq_paths]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    self.row_counts = list(
                        tqdm(
                            pool.map(_read_parquet_num_rows, self.pq_paths),
                            total=len(self.pq_paths),
                            desc="Counting rows in input files",
                        )
                    )
            logger.info(
                f"Dataset {self._log_id} initialized. Total row count: {len(self):,d}"
            )

    def __len__(self) -> int:
        if not self._rows_counted:
            raise RuntimeError(
                "Row counts were not computed (initialized with count_rows=False)."
            )
        return sum(self.row_counts)

    def iter_staged_files(
        self,
        *,
        shuffle_files_with_seed: int | None = None,
        prefetch: int = DEFAULT_PREFETCH_SHARDS,
    ) -> Iterator[tuple[str, Path]]:
        """Yield ``(source_path, local_path)`` with bounded background staging for remote shards."""
        order = _file_order(len(self.pq_paths), shuffle_files_with_seed)
        for idx, (local_path,) in zip(
            order,
            iter_staged_file_tuples(
                self,
                shuffle_files_with_seed=shuffle_files_with_seed,
                prefetch=prefetch,
                require_matching_row_counts=False,
            ),
            strict=True,
        ):
            yield self.pq_paths[idx], local_path

    def stream_record_batches(
        self,
        max_batch_size: int = DEFAULT_BATCH_SIZE,
        shuffle_files_with_seed: int | None = None,
        *,
        columns: Sequence[str] | None = None,
        prefetch: int = DEFAULT_PREFETCH_SHARDS,
    ) -> Iterator[pa.RecordBatch]:
        """Stream Arrow ``RecordBatch``es across all shards with overlapped staging."""
        if shuffle_files_with_seed is not None:
            logger.info(
                f"Dataset {self._log_id} shuffling {len(self.pq_paths)} files with seed {shuffle_files_with_seed}."
            )
        total_bytes_yielded = 0
        start_time = perf_counter()
        n_files = len(self.pq_paths)
        for i, (source_path, local_path) in enumerate(
            self.iter_staged_files(
                shuffle_files_with_seed=shuffle_files_with_seed,
                prefetch=prefetch,
            )
        ):
            logger.info(f"Streaming from file {i + 1}/{n_files}: {source_path}")
            with pq.ParquetFile(local_path) as pqf:
                for batch in pqf.iter_batches(
                    batch_size=max_batch_size, columns=columns
                ):
                    total_bytes_yielded += batch.nbytes
                    elapsed = perf_counter() - start_time
                    if elapsed > 0.0:
                        mib_per_s = (total_bytes_yielded / (1024 * 1024)) / elapsed
                        logger.debug(
                            f"Dataset {self._log_id} yielding record batch. "
                            f"Average streaming throughput: {mib_per_s:.2f} MiB/s"
                        )
                    yield batch


def _file_order(n_files: int, shuffle_files_with_seed: int | None) -> list[int]:
    if shuffle_files_with_seed is None:
        return list(range(n_files))
    rng = np.random.default_rng(seed=shuffle_files_with_seed)
    return [int(i) for i in rng.permutation(n_files)]


def _stage_one_file(
    download_file: Callable[[str, str], object], src: str, dst: Path
) -> int:
    download_file(src, str(dst))
    return dst.stat().st_size


def iter_staged_file_tuples(
    *datasets: ManyParquetFileDataset,
    shuffle_files_with_seed: int | None = None,
    prefetch: int = DEFAULT_PREFETCH_SHARDS,
    require_matching_row_counts: bool = True,
) -> Iterator[tuple[Path, ...]]:
    """Yield aligned local ``Path`` tuples across one or more datasets with concurrent staging.

    Local files are yielded in place without copying. Remote shards are downloaded
    in parallel up to ``prefetch`` tuples ahead into a temporary directory, and each
    staged tuple is deleted as soon as the caller advances (or exits early), keeping
    disk usage bounded to at most ``prefetch + 1`` shard tuples.
    """
    if not datasets:
        raise ValueError("iter_staged_file_tuples requires at least one dataset.")
    if prefetch < 0:
        raise ValueError(f"prefetch must be >= 0, got {prefetch}")

    n_files = len(datasets[0].pq_paths)
    for ds in datasets[1:]:
        if len(ds.pq_paths) != n_files:
            raise ValueError(
                f"Datasets must have the same number of shards: {n_files} vs {len(ds.pq_paths)}"
            )
        if (
            require_matching_row_counts
            and datasets[0]._rows_counted
            and ds._rows_counted
            and datasets[0].row_counts != ds.row_counts
        ):
            raise ValueError(
                f"Dataset shard row counts differ: {datasets[0].row_counts} vs {ds.row_counts}"
            )

    order = _file_order(n_files, shuffle_files_with_seed)
    has_remote = any(not _is_local_path(p) for ds in datasets for p in ds.pq_paths)
    if not has_remote:
        for idx in order:
            yield tuple(_local_path_from_uri(ds.pq_paths[idx]) for ds in datasets)
        return

    max_workers = max(1, len(datasets) * max(1, prefetch))
    max_in_flight = prefetch + 1
    with (
        tempfile.TemporaryDirectory(prefix="luxical_parquet_stage_") as tmp_dir,
        ThreadPoolExecutor(max_workers=max_workers) as executor,
    ):
        tmp_root = Path(tmp_dir)

        def submit_tuple(
            pos: int, idx: int
        ) -> tuple[tuple[Path, ...], list[Path], list[Future[int]], float]:
            paths: list[Path] = []
            temp_paths: list[Path] = []
            futures: list[Future[int]] = []
            t0 = perf_counter()
            for ds_idx, ds in enumerate(datasets):
                src = ds.pq_paths[idx]
                if _is_local_path(src):
                    paths.append(_local_path_from_uri(src))
                else:
                    dst = tmp_root / f"{pos:06d}-{ds_idx}.parquet"
                    paths.append(dst)
                    temp_paths.append(dst)
                    futures.append(
                        executor.submit(_stage_one_file, ds.download_file, src, dst)
                    )
            return tuple(paths), temp_paths, futures, t0

        in_flight: deque[
            tuple[tuple[Path, ...], list[Path], list[Future[int]], float]
        ] = deque()
        next_pos = 0
        while next_pos < n_files and len(in_flight) < max_in_flight:
            in_flight.append(submit_tuple(next_pos, order[next_pos]))
            next_pos += 1

        try:
            completed = 0
            while in_flight:
                paths, temp_paths, futures, t0 = in_flight.popleft()
                total_bytes = sum(f.result() for f in futures)
                completed += 1
                if futures:
                    elapsed = perf_counter() - t0
                    mib = total_bytes / (1024 * 1024)
                    logger.info(
                        "Staged parquet tuple %d/%d in %.3fs (%.1f MiB, %.1f MiB/s)",
                        completed,
                        n_files,
                        elapsed,
                        mib,
                        mib / elapsed if elapsed > 0.0 else 0.0,
                    )
                if next_pos < n_files:
                    in_flight.append(submit_tuple(next_pos, order[next_pos]))
                    next_pos += 1
                try:
                    yield paths
                finally:
                    for p in temp_paths:
                        try:
                            p.unlink()
                        except FileNotFoundError:
                            pass
        finally:
            for _, _, futures, _ in in_flight:
                for f in futures:
                    f.cancel()
