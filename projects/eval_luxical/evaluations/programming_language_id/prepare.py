"""Prepare 10-way programming language identification from GitHub Code.

Current `datasets` rejects the legacy loading script. This module then reads
the pinned converted-parquet commit, and scans the pinned mixed-export commit
for languages that commit does not publish (Go and Rust).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from evaluations.common import (
    CODEPARROT_PARQUET_REVISION,
    CODEPARROT_RAW_REVISION,
    DEFAULT_SEED,
    deduplicate_supervised_pool,
    iter_hf_parquet_row_groups,
    publish_dataset,
    read_json,
    split_grouped_supervised_pool,
    task_cache_dir,
    validate_upload_args,
    write_json,
    write_supervised_parquets,
)

logger = logging.getLogger(__name__)

TASK_ID = "programming_language_id"
TASK_TYPE = "multiclass_classification"
SOURCE_DATASET = "codeparrot/github-code"
SOURCE_LICENSE = "Multiple open-source licenses (see per-file license field)"
# Commit that `refs/convert/parquet` pointed at when these pools were built.
PARQUET_REVISION = CODEPARROT_PARQUET_REVISION
# Commit of the mixed export used for Go and Rust, which that revision omits.
RAW_REVISION = CODEPARROT_RAW_REVISION
SAMPLES_PER_LANGUAGE = 50_000
MAX_FILES_PER_REPO_BASENAME = 200
CODE_MIN_LINES = 20
CODE_MAX_LINES = 400
MAX_CODE_LINE_CHARS = 1_000
RAW_SHARD_COUNT = 1_126
GROUP_COLUMN = "repo_group"
CONVERTED_WORKERS = 4
TASK_DIR = Path(__file__).resolve().parent

# HF config, display label, extensions. C keeps .c and drops .h. GO displays as Go.
LANGUAGES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Python-all", "Python", (".py",)),
    ("JavaScript-all", "JavaScript", (".js",)),
    ("TypeScript-all", "TypeScript", (".ts", ".tsx")),
    ("Java-all", "Java", (".java",)),
    ("C++-all", "C++", (".cpp", ".hpp", ".cc", ".hh", ".c++", ".h++", ".C", ".H")),
    ("C#-all", "C#", (".cs",)),
    ("C-all", "C", (".c",)),
    ("GO-all", "Go", (".go",)),
    ("Rust-all", "Rust", (".rs",)),
    ("PHP-all", "PHP", (".php", ".php3", ".php4", ".php5", ".phps", ".phpt")),
)
_OUTPUT_COLUMNS = ["id", "text", "target"]
_CONVERTED_COLUMNS = ["code", "path", "repo_name"]
_RAW_COLUMNS = ["content", "path", "repo_name"]


def file_extension(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if "." not in name:
        return ""
    return "." + name.rsplit(".", 1)[-1]


def normalize_code(code: str) -> str | None:
    """Drop shebangs and keep files with a substantive, non-minified body."""
    if code.startswith("#!"):
        newline = code.find("\n")
        if newline < 0:
            return None
        code = code[newline + 1 :]
    if not code.strip():
        return None
    line_count = code.count("\n") + 1
    if line_count < CODE_MIN_LINES or line_count > CODE_MAX_LINES:
        return None
    for line in code.split("\n"):
        if len(line) > MAX_CODE_LINE_CHARS:
            return None
    return code


def _text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def repo_basename(repo: str) -> str:
    """Normalize a GitHub ``owner/repo`` name to its lowercase repository basename."""
    return repo.rsplit("/", 1)[-1].strip().lower()


def row_to_example(
    row: dict[str, object],
    display: str,
    extensions: tuple[str, ...],
) -> dict[str, str] | None:
    path = str(row.get("path") or "")
    if file_extension(path) not in extensions:
        return None
    repo = str(row.get("repo_name") or "")
    if not repo:
        return None
    raw = row.get("code")
    if raw is None:
        raw = row.get("content")
    if not isinstance(raw, str):
        return None
    code = normalize_code(raw)
    if code is None:
        return None
    return {
        "id": f"{display}:{repo}:{path}",
        "text": code,
        "target": display,
        "repo_name": repo,
        GROUP_COLUMN: repo_basename(repo),
    }


def _slug(display: str) -> str:
    return display.lower().replace("++", "pp").replace("#", "sharp").replace(" ", "-")


def _language_parquet(cache_dir: Path, display: str) -> Path:
    return cache_dir / "by_language" / f"{_slug(display)}.parquet"


def _part_dir(cache_dir: Path, display: str) -> Path:
    return cache_dir / "by_language" / _slug(display)


def _script_stream_available() -> bool:
    from datasets import load_dataset

    hf_config = LANGUAGES[0][0]
    try:
        load_dataset(
            SOURCE_DATASET,
            name=hf_config,
            split="train",
            revision=RAW_REVISION,
            streaming=True,
        )
    except Exception as exc:
        logger.info(
            "Dataset script failed for %s (%s). Trying %s.",
            hf_config,
            exc.__class__.__name__,
            PARQUET_REVISION,
        )
        return False
    return True


def _converted_files() -> dict[str, list[str]]:
    from huggingface_hub import list_repo_files

    files = list_repo_files(
        SOURCE_DATASET, repo_type="dataset", revision=PARQUET_REVISION
    )
    grouped: dict[str, list[str]] = {}
    for filename in files:
        if not filename.endswith(".parquet"):
            continue
        config = filename.split("/", 1)[0]
        grouped.setdefault(config, []).append(filename)
    for config in grouped:
        grouped[config].sort()
    return grouped


def _reusable_language_parquet(path: Path, samples_per_language: int) -> bool:
    if not path.exists():
        return False
    frame = pd.read_parquet(path, columns=["id", "repo_name"])
    if len(frame) < samples_per_language:
        return False
    groups = frame["repo_name"].astype(str).map(repo_basename)
    return int(groups.value_counts().max()) <= MAX_FILES_PER_REPO_BASENAME


def collect_converted(
    hf_config: str,
    display: str,
    extensions: tuple[str, ...],
    filenames: list[str],
    out_path: Path,
    *,
    samples_per_language: int = SAMPLES_PER_LANGUAGE,
) -> Path:
    # A finished language file is reused only if it already obeys the repo-basename cap.
    if _reusable_language_parquet(out_path, samples_per_language):
        logger.info("Reusing converted parquet for %s", display)
        return out_path
    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    repo_group_counts: Counter[str] = Counter()
    for table in iter_hf_parquet_row_groups(
        SOURCE_DATASET,
        filenames,
        columns=_CONVERTED_COLUMNS,
        seed=DEFAULT_SEED,
        revision=PARQUET_REVISION,
    ):
        for raw_row in table.to_pylist():
            example = row_to_example(raw_row, display, extensions)
            if example is None or example["id"] in seen_ids:
                continue
            group = example[GROUP_COLUMN]
            if repo_group_counts[group] >= MAX_FILES_PER_REPO_BASENAME:
                continue
            digest = _text_hash(example["text"])
            if digest in seen_hashes:
                continue
            seen_ids.add(example["id"])
            seen_hashes.add(digest)
            repo_group_counts[group] += 1
            rows.append(example)
            if len(rows) >= samples_per_language:
                break
        logger.info("%s: kept %s files from %s", display, f"{len(rows):,}", hf_config)
        if len(rows) >= samples_per_language:
            break
    if len(rows) < samples_per_language:
        raise RuntimeError(
            f"{display} ({hf_config}) yielded {len(rows):,} files; "
            f"needed {samples_per_language:,}."
        )
    frame = pd.DataFrame(rows[:samples_per_language])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)
    logger.info("Wrote %s %s files", f"{len(frame):,}", display)
    return out_path


def _load_completed_parts(
    cache_dir: Path, display: str, next_shard: int
) -> tuple[set[str], set[str], Counter[str], int]:
    folder = _part_dir(cache_dir, display)
    if not folder.exists():
        return set(), set(), Counter(), 0
    ids: set[str] = set()
    hashes: set[str] = set()
    repo_group_counts: Counter[str] = Counter()
    count = 0
    for path in sorted(folder.glob("shard-*.parquet")):
        shard_index = int(path.stem.split("-")[1])
        if shard_index >= next_shard:
            path.unlink()
            continue
        frame = pd.read_parquet(path, columns=["id", "text", "repo_name"])
        ids.update(frame["id"].astype(str).tolist())
        hashes.update(_text_hash(text) for text in frame["text"].astype(str).tolist())
        repo_group_counts.update(
            repo_basename(repo) for repo in frame["repo_name"].astype(str).tolist()
        )
        count += len(frame)
    return ids, hashes, repo_group_counts, count


def collect_from_raw_shards(
    languages: list[tuple[str, str, tuple[str, ...]]],
    cache_dir: Path,
    *,
    samples_per_language: int = SAMPLES_PER_LANGUAGE,
) -> None:
    """Scan mixed shards until each missing language reaches the file quota."""
    state_path = cache_dir / "raw_scan_state.json"
    state = read_json(state_path) if state_path.exists() else {"next_shard": 0}
    next_shard = int(state.get("next_shard", 0))
    seen_ids: dict[str, set[str]] = {}
    seen_hashes: dict[str, set[str]] = {}
    repo_group_counts: dict[str, Counter[str]] = {}
    counts: dict[str, int] = {}
    extensions_for: dict[str, tuple[str, ...]] = {}
    for _, display, extensions in languages:
        ids, hashes, group_counts, count = _load_completed_parts(
            cache_dir, display, next_shard
        )
        seen_ids[display] = ids
        seen_hashes[display] = hashes
        repo_group_counts[display] = group_counts
        counts[display] = count
        extensions_for[display] = extensions
        logger.info("Raw-scan resume %s has %s files", display, f"{count:,}")

    ext_to_display = {
        extension: display
        for display, extensions in extensions_for.items()
        for extension in extensions
    }
    filenames = [
        f"data/train-{index:05d}-of-{RAW_SHARD_COUNT:05d}.parquet"
        for index in range(RAW_SHARD_COUNT)
    ]
    for index in range(next_shard, RAW_SHARD_COUNT):
        if all(counts[display] >= samples_per_language for display in counts):
            break
        active = {
            display for display, count in counts.items() if count < samples_per_language
        }
        active_exts = {
            extension
            for extension, display in ext_to_display.items()
            if display in active
        }
        logger.info(
            "Scanning raw shard %s/%s counts=%s",
            index,
            RAW_SHARD_COUNT,
            {name: f"{counts[name]:,}" for name in sorted(counts)},
        )
        buckets: dict[str, list[dict[str, str]]] = {display: [] for display in active}
        for table in iter_hf_parquet_row_groups(
            SOURCE_DATASET,
            [filenames[index]],
            columns=_RAW_COLUMNS,
            seed=None,
            revision=RAW_REVISION,
        ):
            if all(
                counts[display] + len(buckets[display]) >= samples_per_language
                for display in active
            ):
                break
            for raw_row in table.to_pylist():
                path = str(raw_row.get("path") or "")
                extension = file_extension(path)
                if extension not in active_exts:
                    continue
                display = ext_to_display[extension]
                if counts[display] + len(buckets[display]) >= samples_per_language:
                    continue
                example = row_to_example(raw_row, display, extensions_for[display])
                if example is None or example["id"] in seen_ids[display]:
                    continue
                group = example[GROUP_COLUMN]
                if repo_group_counts[display][group] >= MAX_FILES_PER_REPO_BASENAME:
                    continue
                digest = _text_hash(example["text"])
                if digest in seen_hashes[display]:
                    continue
                seen_ids[display].add(example["id"])
                seen_hashes[display].add(digest)
                repo_group_counts[display][group] += 1
                buckets[display].append(example)
        for display, examples in buckets.items():
            if not examples:
                continue
            part_dir = _part_dir(cache_dir, display)
            part_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(examples).to_parquet(
                part_dir / f"shard-{index:05d}.parquet", index=False
            )
            counts[display] += len(examples)
        write_json(state_path, {"next_shard": index + 1})
        logger.info(
            "Finished raw shard %s counts=%s",
            index,
            {name: f"{counts[name]:,}" for name in sorted(counts)},
        )

    short = {
        display: count
        for display, count in counts.items()
        if count < samples_per_language
    }
    if short:
        raise RuntimeError(
            f"Raw shard scan ended short of {samples_per_language:,} files: {short}"
        )


def _frame_for_language(cache_dir: Path, display: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    single = _language_parquet(cache_dir, display)
    if single.exists():
        frames.append(pd.read_parquet(single))
    folder = _part_dir(cache_dir, display)
    if folder.exists():
        for path in sorted(folder.glob("shard-*.parquet")):
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError(f"No collected rows for {display}")
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.drop_duplicates(subset=["id"], keep="first")
    if GROUP_COLUMN not in frame.columns:
        frame[GROUP_COLUMN] = frame["repo_name"].astype(str).map(repo_basename)
    if len(frame) < SAMPLES_PER_LANGUAGE:
        raise RuntimeError(
            f"{display} has {len(frame):,} unique files; needed {SAMPLES_PER_LANGUAGE:,}."
        )
    return frame.iloc[:SAMPLES_PER_LANGUAGE].reset_index(drop=True)


def build_pool(cache_dir: Path) -> pd.DataFrame:
    if _script_stream_available():
        raise RuntimeError(
            "The github-code dataset script loaded, but prepare only implements "
            "the parquet-revision and raw-shard fallbacks."
        )
    available = _converted_files()
    converted: list[tuple[str, str, tuple[str, ...]]] = []
    raw_needed: list[tuple[str, str, tuple[str, ...]]] = []
    for spec in LANGUAGES:
        hf_config = spec[0]
        if available.get(hf_config):
            converted.append(spec)
        else:
            logger.info(
                "%s is absent from %s; scanning raw shards.",
                hf_config,
                PARQUET_REVISION,
            )
            raw_needed.append(spec)

    futures = []
    with ThreadPoolExecutor(max_workers=CONVERTED_WORKERS + 1) as executor:
        for hf_config, display, extensions in converted:
            futures.append(
                executor.submit(
                    collect_converted,
                    hf_config,
                    display,
                    extensions,
                    available[hf_config],
                    _language_parquet(cache_dir, display),
                )
            )
        if raw_needed:
            futures.append(
                executor.submit(collect_from_raw_shards, raw_needed, cache_dir)
            )
        for future in as_completed(futures):
            future.result()

    frames = [_frame_for_language(cache_dir, display) for _, display, _ in LANGUAGES]
    pool = pd.concat(frames, ignore_index=True)
    if pool["id"].duplicated().any():
        raise ValueError("File ids are not unique across languages")
    pool = deduplicate_supervised_pool(pool, is_multilabel=False)
    logger.info(
        "Code pool has %s rows across %s repo groups",
        f"{len(pool):,}",
        f"{pool[GROUP_COLUMN].nunique():,}",
    )
    return pool


def prepare(*, upload: bool = False, repo_id: str | None = None) -> dict[str, Path]:
    validate_upload_args(upload=upload, repo_id=repo_id)
    cache_dir = task_cache_dir(TASK_ID)
    pool = build_pool(cache_dir)
    train, validation, test = split_grouped_supervised_pool(
        pool,
        group_column=GROUP_COLUMN,
        seed=DEFAULT_SEED,
    )
    splits: list[pd.DataFrame] = []
    for name, part in ("train", train), ("validation", validation), ("test", test):
        trimmed = part.loc[:, _OUTPUT_COLUMNS].reset_index(drop=True)
        logger.info(
            "%s rows=%s class_counts=%s",
            name,
            f"{len(trimmed):,}",
            trimmed["target"].value_counts().to_dict(),
        )
        splits.append(trimmed)
    train, validation, test = splits
    paths = write_supervised_parquets(cache_dir, train, validation, test)
    publish_dataset(
        upload=upload,
        repo_id=repo_id,
        local_files=paths,
        dataset_json_path=TASK_DIR / "dataset.json",
        task_id=TASK_ID,
        task_type=TASK_TYPE,
        source_license=SOURCE_LICENSE,
    )
    return paths


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--repo-id", default=None)
    args = parser.parse_args(argv)
    prepare(upload=args.upload, repo_id=args.repo_id)


if __name__ == "__main__":
    main()
