"""Shared helpers for evaluation task prepare/baseline scripts."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def as_data_frame(value: object) -> pd.DataFrame:
    """Narrow a value pandas types as a DataFrame-or-Series union."""
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame, got {type(value).__name__}.")
    return value


def as_series(value: object) -> pd.Series:
    """Narrow a value pandas types as a Series-or-array union."""
    if not isinstance(value, pd.Series):
        raise TypeError(f"Expected a Series, got {type(value).__name__}.")
    return value


CACHE_ROOT = Path.home() / ".cache" / "embeval_tasks"

DEFAULT_SEED = 42
# Commit SHAs, not branch names. An unpinned prepare rereads whatever the
# branch points at, which changes the sampled pool from run to run.
FINEWIKI_REVISION = "8bd13e72e6a002407649b3e898535f42ceb1aeb9"
FINEWEB_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
FINEWEB2_REVISION = "af9c13333eb981300149d5ca60a8e9d659b276b9"
FINEPDFS_REVISION = "220bac3acbf07789502c621d2d33952f51ac7f86"
FINEWEB_EDU_ANNOTATIONS_REVISION = "72df4c92fb1b48beceb16016e8f695ec40a6c3a5"
PES2O_REVISION = "636a503e44a3ca1b58e01fb61eab0825cd574de0"
CODEPARROT_RAW_REVISION = "b5661e6b17396364b2bcf8e68977b0d28e1ebd19"
CODEPARROT_PARQUET_REVISION = "b88aff789d4fe05af7cd4faa78cdfe855930e40c"
GO_EMOTIONS_REVISION = "add492243ff905527e67aeb8b80c082af02207c3"
AMAZON_METADATA_REVISION = "68ab448ab96430afbeef4d1bda0e6952aa47e41d"
ARXIV_METADATA_REVISION = "c428226b689a0e17db2cd55265133b9eca15d97f"
LARGE_POOL_THRESHOLD = 500_000
LARGE_TRAIN_SIZE = 400_000
LARGE_VAL_SIZE = 50_000
LARGE_TEST_SIZE = 50_000
SMALL_SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
HF_ROW_GROUP_PREFETCH = 8


def task_cache_dir(task_id: str) -> Path:
    path = CACHE_ROOT / task_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_supervised_parquets(
    cache_dir: Path,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, Path]:
    """Write train/validation/test parquets with columns id, text, target."""
    paths = {
        "train": cache_dir / "train.parquet",
        "validation": cache_dir / "validation.parquet",
        "test": cache_dir / "test.parquet",
    }
    for split_name, frame in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        # Supervised parquets are id, text, and target, with unique ids.
        required = {"id", "text", "target"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Supervised frame missing columns: {sorted(missing)}")
        if as_series(frame["id"]).isna().any() or as_series(frame["text"]).isna().any():
            raise ValueError("id and text columns cannot contain null values")
        if as_series(frame["id"]).duplicated().any():
            raise ValueError("id column must be unique")
        frame.to_parquet(paths[split_name], index=False)
        logger.info("Wrote %s rows to %s", f"{len(frame):,}", paths[split_name])
    return paths


def normalize_text_for_dedup(text: str) -> str:
    """Normalize text for exact/whitespace/case-insensitive deduplication."""
    return " ".join(text.lower().split())


def deduplicate_supervised_pool(
    frame: pd.DataFrame,
    *,
    is_multilabel: bool = False,
) -> pd.DataFrame:
    """Drop conflicting-label normalized duplicates and keep the first copy of exact duplicates."""
    work = frame.reset_index(drop=True)
    if len(work) == 0:
        return work
    norm_keys = [normalize_text_for_dedup(str(t)) for t in work["text"].tolist()]
    if is_multilabel:
        target_keys = [
            tuple(sorted(str(x) for x in row)) for row in work["target"].tolist()
        ]
    else:
        target_keys = [str(x) for x in work["target"].tolist()]

    seen_targets: dict[str, set[object]] = defaultdict(set)
    for norm_key, target_key in zip(norm_keys, target_keys, strict=True):
        seen_targets[norm_key].add(target_key)
    conflicting = {k for k, targets in seen_targets.items() if len(targets) > 1}

    keep_indices: list[int] = []
    emitted: set[str] = set()
    n_conflicting_rows = 0
    n_duplicate_rows = 0
    for idx, norm_key in enumerate(norm_keys):
        if norm_key in conflicting:
            n_conflicting_rows += 1
            continue
        if norm_key in emitted:
            n_duplicate_rows += 1
            continue
        emitted.add(norm_key)
        keep_indices.append(idx)

    logger.info(
        "Deduplicated pool: %s -> %s rows (%s duplicate rows dropped, %s conflicting rows across %s texts dropped)",
        f"{len(work):,}",
        f"{len(keep_indices):,}",
        f"{n_duplicate_rows:,}",
        f"{n_conflicting_rows:,}",
        f"{len(conflicting):,}",
    )
    return as_data_frame(work.iloc[keep_indices]).reset_index(drop=True)


def split_multilabel_stratified(
    frame: pd.DataFrame,
    *,
    fractions: tuple[float, float, float] = SMALL_SPLIT_FRACTIONS,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically stratify a multilabel frame into train/val/test via iterative stratification."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1.0, got {fractions}")
    work = frame.reset_index(drop=True)
    n = len(work)
    if n < 3:
        raise ValueError(f"Need at least 3 rows to split, got {n}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()

    label_lists: list[list[str]] = [
        [str(x) for x in row] for row in work["target"].tolist()
    ]
    label_to_rows: dict[str, list[int]] = defaultdict(list)
    for idx in order:
        for label in label_lists[idx]:
            label_to_rows[label].append(idx)

    desired_rows = [n * frac for frac in fractions]
    desired_labels: dict[str, list[float]] = {
        label: [len(rows) * frac for frac in fractions]
        for label, rows in label_to_rows.items()
    }
    assigned = np.full(n, -1, dtype=np.int8)
    remaining_per_label = Counter(
        {label: len(rows) for label, rows in label_to_rows.items()}
    )

    while True:
        active_labels = [
            (count, label) for label, count in remaining_per_label.items() if count > 0
        ]
        if not active_labels:
            break
        active_labels.sort()
        rarest_label = active_labels[0][1]

        for idx in label_to_rows[rarest_label]:
            if assigned[idx] != -1:
                continue
            label_needs = desired_labels[rarest_label]
            max_need = max(label_needs)
            candidates = [
                s for s in range(3) if np.isclose(label_needs[s], max_need, atol=1e-9)
            ]
            if len(candidates) > 1:
                max_row_need = max(desired_rows[s] for s in candidates)
                candidates = [
                    s
                    for s in candidates
                    if np.isclose(desired_rows[s], max_row_need, atol=1e-9)
                ]
            chosen = (
                candidates[0] if len(candidates) == 1 else int(rng.choice(candidates))
            )
            assigned[idx] = chosen
            desired_rows[chosen] -= 1.0
            for label in label_lists[idx]:
                desired_labels[label][chosen] -= 1.0
                remaining_per_label[label] -= 1

    for idx in order:
        if assigned[idx] == -1:
            chosen = int(np.argmax(desired_rows))
            assigned[idx] = chosen
            desired_rows[chosen] -= 1.0

    train = as_data_frame(work.iloc[np.flatnonzero(assigned == 0)]).reset_index(
        drop=True
    )
    validation = as_data_frame(work.iloc[np.flatnonzero(assigned == 1)]).reset_index(
        drop=True
    )
    test = as_data_frame(work.iloc[np.flatnonzero(assigned == 2)]).reset_index(
        drop=True
    )
    return train, validation, test


def split_supervised_pool(
    frame: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    stratify_column: str | None = "target",
    chronological: bool = False,
    date_column: str | None = None,
    split_fractions: tuple[float, float, float] = SMALL_SPLIT_FRACTIONS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply the shared supervised row-cap and train/validation/test split."""
    if chronological:
        if date_column is None:
            raise ValueError("date_column is required when chronological=True")
        return _chronological_split(frame, date_column=date_column)

    work = frame.reset_index(drop=True)
    n = len(work)
    if n == 0:
        raise ValueError("Cannot split an empty supervised pool")

    stratify = None
    if stratify_column is not None and stratify_column in work.columns:
        labels = as_series(work[stratify_column])
        if labels.map(lambda x: isinstance(x, (list, tuple, set, np.ndarray))).any():
            stratify = None
        else:
            counts = labels.value_counts()
            if (counts >= 2).all() and counts.size >= 2:
                stratify = labels

    if n >= LARGE_POOL_THRESHOLD:
        if stratify is not None:
            sampled_raw, _ = train_test_split(
                work,
                train_size=LARGE_POOL_THRESHOLD,
                random_state=seed,
                stratify=stratify,
            )
            sampled = as_data_frame(sampled_raw)
        else:
            sampled = as_data_frame(
                work.sample(n=LARGE_POOL_THRESHOLD, random_state=seed)
            )
        sampled = sampled.reset_index(drop=True)
        stratify_sampled = (
            as_series(sampled[stratify_column])
            if stratify is not None and stratify_column is not None
            else None
        )
        train_raw, temp_raw = train_test_split(
            sampled,
            train_size=LARGE_TRAIN_SIZE,
            random_state=seed,
            stratify=stratify_sampled,
        )
        train, temp = as_data_frame(train_raw), as_data_frame(temp_raw)
        stratify_temp = (
            as_series(temp[stratify_column])
            if stratify is not None and stratify_column is not None
            else None
        )
        validation_raw, test_raw = train_test_split(
            temp,
            test_size=0.5,
            random_state=seed,
            stratify=stratify_temp,
        )
        validation, test = as_data_frame(validation_raw), as_data_frame(test_raw)
        return (
            train.reset_index(drop=True),
            validation.reset_index(drop=True),
            test.reset_index(drop=True),
        )

    train_frac, val_frac, test_frac = split_fractions
    train_raw, temp_raw = train_test_split(
        work,
        test_size=(val_frac + test_frac),
        random_state=seed,
        stratify=stratify,
    )
    train, temp = as_data_frame(train_raw), as_data_frame(temp_raw)
    relative_test = test_frac / (val_frac + test_frac)
    stratify_temp = (
        as_series(temp[stratify_column])
        if stratify is not None and stratify_column is not None
        else None
    )
    validation_raw, test_raw = train_test_split(
        temp,
        test_size=relative_test,
        random_state=seed,
        stratify=stratify_temp,
    )
    validation, test = as_data_frame(validation_raw), as_data_frame(test_raw)
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def _chronological_split(
    frame: pd.DataFrame,
    *,
    date_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = frame.sort_values(date_column, kind="mergesort").reset_index(drop=True)
    n = len(work)
    if n >= LARGE_POOL_THRESHOLD:
        capped = work.iloc[-LARGE_POOL_THRESHOLD:].reset_index(drop=True)
        train = capped.iloc[:LARGE_TRAIN_SIZE].reset_index(drop=True)
        validation = capped.iloc[
            LARGE_TRAIN_SIZE : LARGE_TRAIN_SIZE + LARGE_VAL_SIZE
        ].reset_index(drop=True)
        test = capped.iloc[LARGE_TRAIN_SIZE + LARGE_VAL_SIZE :].reset_index(drop=True)
        return train, validation, test

    train_end = int(n * SMALL_SPLIT_FRACTIONS[0])
    val_end = train_end + int(n * SMALL_SPLIT_FRACTIONS[1])
    if val_end <= train_end:
        val_end = min(n - 1, train_end + 1)
    train = work.iloc[:train_end].reset_index(drop=True)
    validation = work.iloc[train_end:val_end].reset_index(drop=True)
    test = work.iloc[val_end:].reset_index(drop=True)
    if len(test) == 0 and len(validation) > 1:
        test = validation.iloc[-1:].reset_index(drop=True)
        validation = validation.iloc[:-1].reset_index(drop=True)
    return train, validation, test


def _rows_in_groups(
    frame: pd.DataFrame, group_column: str, groups: list[str]
) -> pd.DataFrame:
    group_values = as_series(frame[group_column]).astype(str)
    return as_data_frame(frame[group_values.isin(groups)])


def split_grouped_supervised_pool(
    frame: pd.DataFrame,
    *,
    group_column: str,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split so all rows sharing *group_column* stay in the same split."""
    work = frame.reset_index(drop=True)
    groups = as_series(work[group_column]).astype(str).unique().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_groups = len(groups)
    if n_groups < 3:
        raise ValueError(f"Need at least 3 groups to split, got {n_groups}")

    if len(work) >= LARGE_POOL_THRESHOLD:
        # Grow group sets until we approximately hit 400k/50k/50k rows.
        train_groups: list[str] = []
        val_groups: list[str] = []
        test_groups: list[str] = []
        train_n = val_n = test_n = 0
        group_sizes = work.groupby(group_column).size().to_dict()
        for group in groups:
            size = int(group_sizes[group])
            if train_n < LARGE_TRAIN_SIZE:
                train_groups.append(group)
                train_n += size
            elif val_n < LARGE_VAL_SIZE:
                val_groups.append(group)
                val_n += size
            elif test_n < LARGE_TEST_SIZE:
                test_groups.append(group)
                test_n += size
            if (
                train_n >= LARGE_TRAIN_SIZE
                and val_n >= LARGE_VAL_SIZE
                and test_n >= LARGE_TEST_SIZE
            ):
                break
        train = _rows_in_groups(work, group_column, train_groups)
        validation = _rows_in_groups(work, group_column, val_groups)
        test = _rows_in_groups(work, group_column, test_groups)
        return (
            train.reset_index(drop=True),
            validation.reset_index(drop=True),
            test.reset_index(drop=True),
        )

    n_train = max(1, int(n_groups * SMALL_SPLIT_FRACTIONS[0]))
    n_val = max(1, int(n_groups * SMALL_SPLIT_FRACTIONS[1]))
    train_set = set(groups[:n_train])
    val_set = set(groups[n_train : n_train + n_val])
    test_set = set(groups[n_train + n_val :])
    if not test_set and val_set:
        moved = next(iter(val_set))
        val_set.remove(moved)
        test_set.add(moved)
    train = _rows_in_groups(work, group_column, list(train_set))
    validation = _rows_in_groups(work, group_column, list(val_set))
    test = _rows_in_groups(work, group_column, list(test_set))
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def upload_private_dataset(
    *,
    repo_id: str,
    local_files: dict[str, Path],
    dataset_json_path: Path,
    task_id: str,
    task_type: str,
    source_license: str,
    private: bool = True,
) -> str:
    """Upload parquet files to a private HF dataset and update dataset.json."""
    from huggingface_hub import HfApi, whoami

    identity = whoami()
    orgs = {org["name"] for org in identity.get("orgs", [])}
    org_name = repo_id.split("/")[0]
    if org_name not in orgs and identity.get("name") != org_name:
        raise PermissionError(
            f"Logged-in Hugging Face user cannot write to org {org_name!r}. "
            f"Available orgs: {sorted(orgs)}"
        )

    api = HfApi()
    revision: str | None
    try:
        api.create_repo(
            repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True
        )
        for _, path in local_files.items():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=path.name,
                repo_id=repo_id,
                repo_type="dataset",
            )
        info = api.dataset_info(repo_id)
        revision = info.sha
    except Exception as error:
        logger.error("Hugging Face upload failed for %s: %s", repo_id, error)
        revision = None
    payload = {
        "task_id": task_id,
        "task_type": task_type,
        "repo_id": repo_id,
        "private": private,
        "revision": revision,
        "source_license": source_license,
        "files": {key: path.name for key, path in local_files.items()},
    }
    write_json(dataset_json_path, payload)
    if revision is None:
        raise PermissionError(
            f"Failed to upload {repo_id}. Wrote dataset.json with revision=null. "
            f"Use a Hugging Face token with write access to {org_name!r}."
        )
    logger.info("Uploaded %s at revision %s", repo_id, revision)
    return revision


def download_prepared_dataset(
    dataset_json: str | Path,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Path]:
    """Download the prepared files recorded in ``dataset.json`` into the task cache.

    The JSON is the record :func:`upload_private_dataset` writes: ``repo_id``,
    ``revision``, and ``files``. Each file is fetched at that revision into
    ``~/.cache/embeval_tasks/<task_id>/``. A null revision means those files
    were never published.
    """
    record_path = Path(dataset_json)
    payload = read_json(record_path)
    task_id = payload.get("task_id")
    repo_id = payload.get("repo_id")
    revision = payload.get("revision")
    files = payload.get("files")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError(f"{record_path} is missing a task_id.")
    if not isinstance(repo_id, str) or not repo_id:
        raise ValueError(f"{record_path} is missing a repo_id.")
    if not isinstance(revision, str) or not revision:
        raise ValueError(
            f"{record_path} has no revision, so {task_id or repo_id} has not been published."
        )
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{record_path} does not list any files.")

    destination = task_cache_dir(task_id) if cache_dir is None else Path(cache_dir)
    destination.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    downloaded: dict[str, Path] = {}
    for role, filename in files.items():
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"{record_path} files[{role!r}] is not a filename.")
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            local_dir=destination,
            local_dir_use_symlinks=False,
        )
        downloaded[str(role)] = Path(local_path)
    logger.info(
        "Downloaded %s prepared files for %s at revision %s",
        len(downloaded),
        task_id,
        revision,
    )
    return downloaded


def validate_upload_args(*, upload: bool, repo_id: str | None) -> None:
    """Fail fast before dataset preparation when upload is requested without a repo_id."""
    if upload and not repo_id:
        raise ValueError("`repo_id` is required when `upload=True`.")


def publish_dataset(
    *,
    upload: bool,
    repo_id: str | None,
    local_files: dict[str, Path],
    dataset_json_path: Path,
    task_id: str,
    task_type: str,
    source_license: str,
) -> str | None:
    """Optionally upload to Hugging Face Hub, always writing a local dataset.json."""
    validate_upload_args(upload=upload, repo_id=repo_id)
    if upload:
        assert repo_id is not None
        try:
            return upload_private_dataset(
                repo_id=repo_id,
                local_files=local_files,
                dataset_json_path=dataset_json_path,
                task_id=task_id,
                task_type=task_type,
                source_license=source_license,
            )
        except Exception as error:
            logger.error(
                "Upload of %s failed; recording revision=null: %s", repo_id, error
            )
    write_json(
        dataset_json_path,
        {
            "task_id": task_id,
            "task_type": task_type,
            "repo_id": repo_id,
            "revision": None,
            "source_license": source_license,
            "files": {key: path.name for key, path in local_files.items()},
        },
    )
    return None


def iter_hf_parquet_row_groups(
    repo_id: str,
    filenames: Sequence[str],
    *,
    columns: list[str],
    seed: int | None = None,
    revision: str | None = None,
    prefetch: int = HF_ROW_GROUP_PREFETCH,
) -> Iterator[pa.Table]:
    """Stream row groups from remote HF dataset parquet files without full downloads.

    *revision* is a commit SHA. Without it, the Hub serves the current default
    branch, and a later prepare can read different bytes for the same path.
    With *seed*, file order and row-group order within each file are shuffled so
    quota-limited consumers see a spread of each file rather than its sorted head.
    Callers stop iterating once their quotas fill; pending prefetches are cancelled.
    """
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    rng = np.random.default_rng(seed) if seed is not None else None
    ordered = list(filenames)
    if rng is not None:
        rng.shuffle(ordered)

    def remote_path(filename: str) -> str:
        pinned = f"@{revision}" if revision else ""
        return f"datasets/{repo_id}{pinned}/{filename}"

    def tasks() -> Iterator[tuple[str, int]]:
        for filename in ordered:
            with fs.open(remote_path(filename)) as handle:
                n_groups = pq.ParquetFile(handle).num_row_groups
            indices = np.arange(n_groups)
            if rng is not None:
                rng.shuffle(indices)
            for index in indices:
                yield filename, int(index)

    def read(task: tuple[str, int]) -> pa.Table:
        filename, index = task
        with fs.open(remote_path(filename)) as handle:
            return pq.ParquetFile(handle).read_row_group(index, columns=columns)

    with ThreadPoolExecutor(max_workers=prefetch) as pool:
        pending: deque[Future[pa.Table]] = deque()
        task_iter = tasks()
        try:
            for task in task_iter:
                pending.append(pool.submit(read, task))
                if len(pending) >= prefetch:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
