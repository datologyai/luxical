"""Shared prepare runner for paired document matching task instances."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from tqdm.auto import tqdm

from embeval.tasks.paired_document_matching.split_data import (
    MIN_HALF_BALANCE_RATIO,
    bisect_code_cleanly,
    bisect_text_cleanly,
)
from evaluations.common import (
    DEFAULT_SEED,
    normalize_text_for_dedup,
    task_cache_dir,
    upload_private_dataset,
    validate_upload_args,
    write_json,
)

logger = logging.getLogger(__name__)

SplitMode = Literal["natural_language", "code"]
PROSE_MIN_CHARS = 500
PROSE_MAX_CHARS = 50_000
PROSE_MIN_HALF_CHARS = 100
CODE_MIN_LINES = 20
CODE_MAX_LINES = 400
PAIRED_MATCHING_N_DOCS = 25_000
EVALUATIONS_ROOT = Path(__file__).resolve().parent
_DATASET_SCRIPT_ERROR = "Dataset scripts are no longer supported"
_HTTP_READ_TIMEOUT_SECONDS = 300


@dataclass(frozen=True, kw_only=True)
class PairedDocumentMatchingConfig:
    task_id: str
    source_dataset: str
    source_config: str | None
    source_revision: str | None
    source_split: str
    source_license: str
    split_mode: SplitMode
    repo_id: str | None = None
    text_field: str = "text"
    id_field: str | None = None
    filter_fn: Callable[[dict[str, Any]], bool] | None = None
    map_row: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None
    n_docs: int = PAIRED_MATCHING_N_DOCS
    seed: int = DEFAULT_SEED
    streaming: bool = True
    # When set, stream Parquet files under this prefix instead of a dataset script.
    parquet_prefix: str | None = None
    # Applied before the scan budget so rejected paths do not count as scanned.
    path_suffixes: tuple[str, ...] | None = None
    # Cap accepted documents per normalized repo basename (for codeparrot forks).
    max_docs_per_repo_basename: int | None = None


def _iter_hub_jsonl_gz(
    repo_id: str,
    prefix: str,
    revision: str | None,
) -> Iterator[dict[str, Any]]:
    """Stream JSONL.gz shards for Hub datasets that still publish a loading script.

    Current ``datasets`` rejects those scripts, but the underlying shards are
    line-delimited JSON. Reading them over HTTP lets preparation stop once
    enough documents are accepted, without downloading every shard.
    """
    from huggingface_hub import HfApi, get_token, hf_hub_url

    files = sorted(
        path
        for path in HfApi().list_repo_files(
            repo_id, repo_type="dataset", revision=revision
        )
        if path.startswith(prefix) and path.endswith(".json.gz")
    )
    if not files:
        raise FileNotFoundError(f"No json.gz shards under {prefix!r} in {repo_id}")
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    for filename in files:
        url = hf_hub_url(repo_id, filename, repo_type="dataset", revision=revision)
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(
            request, timeout=_HTTP_READ_TIMEOUT_SECONDS
        ) as response:
            with gzip.GzipFile(fileobj=response) as compressed:
                for line in compressed:
                    if not line.strip():
                        continue
                    yield json.loads(line)


def _parquet_file_urls(repo_id: str, revision: str | None, prefix: str) -> list[str]:
    """List Parquet objects under *prefix*.

    Config names such as ``C++`` and ``C#`` stay literal path segments.
    Percent-encoding them makes the Hub filesystem miss the objects.
    """
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo_id, repo_type="dataset", revision=revision)
    selected = sorted(
        path for path in files if path.startswith(prefix) and path.endswith(".parquet")
    )
    if not selected:
        revision_label = revision or "main"
        raise FileNotFoundError(
            f"No parquet files under {prefix!r} in {repo_id}@{revision_label}"
        )
    revision_suffix = f"@{revision}" if revision else ""
    base = f"hf://datasets/{repo_id}{revision_suffix}/"
    return [f"{base}{path}" for path in selected]


def _iter_source_rows(config: PairedDocumentMatchingConfig) -> Iterator[dict[str, Any]]:
    # Dataset loading stays inside the download so tests can import the config.
    from datasets import load_dataset

    if config.parquet_prefix is not None:
        data_files = _parquet_file_urls(
            config.source_dataset, config.source_revision, config.parquet_prefix
        )
        logger.info(
            "Streaming %s parquet files from %s prefix %s",
            f"{len(data_files):,}",
            config.source_dataset,
            config.parquet_prefix,
        )
        dataset = load_dataset(
            "parquet",
            data_files=data_files,
            split="train",
            streaming=True,
        )
        rows: Iterator[dict[str, Any]] = iter(dataset)
    else:
        load_kwargs: dict[str, Any] = {
            "path": config.source_dataset,
            "split": config.source_split,
            "streaming": config.streaming,
        }
        if config.source_config is not None:
            load_kwargs["name"] = config.source_config
        if config.source_revision is not None:
            load_kwargs["revision"] = config.source_revision
        try:
            dataset = load_dataset(**load_kwargs)
        except RuntimeError as exc:
            if _DATASET_SCRIPT_ERROR not in str(exc) or config.source_config is None:
                raise
            prefix = f"data/{config.source_config}/{config.source_split}-"
            logger.info(
                "Dataset script unsupported for %s; streaming %s",
                config.source_dataset,
                prefix,
            )
            rows = _iter_hub_jsonl_gz(
                config.source_dataset, prefix, config.source_revision
            )
        else:
            rows = iter(dataset)
    suffixes = config.path_suffixes
    if suffixes is None:
        yield from rows
        return
    for row in rows:
        path = str(row.get("path") or "")
        if path.endswith(suffixes):
            yield row


def _half_hash(text: str) -> str:
    return hashlib.sha1(normalize_text_for_dedup(text).encode("utf-8")).hexdigest()


def _repo_basename_from_doc_id(doc_id: str) -> str:
    # CodeParrot doc ids are formatted as "{owner}/{repo}/{file_path}".
    parts = doc_id.split("/", 2)
    if len(parts) >= 2:
        return parts[1].strip().lower()
    return parts[0].strip().lower()


def prepare_paired_document_matching(
    config: PairedDocumentMatchingConfig,
    *,
    force: bool = False,
) -> Path:
    """Stream source docs, bisect until n_docs succeed, write documents.parquet."""
    cache_dir = task_cache_dir(config.task_id)
    output_path = cache_dir / "documents.parquet"
    partial_path = cache_dir / "documents.partial.parquet"
    if force:
        output_path.unlink(missing_ok=True)
        partial_path.unlink(missing_ok=True)
    if output_path.exists():
        existing_rows = len(pd.read_parquet(output_path, columns=["document_id"]))
        if existing_rows == config.n_docs * 2:
            logger.info("Reusing existing %s", output_path)
            return output_path

    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_half_hashes: set[str] = set()
    repo_counts: Counter[str] = Counter()
    accepted = 0
    if partial_path.exists():
        partial = pd.read_parquet(partial_path)
        rows = partial.to_dict("records")
        seen_ids = set(partial["original_document_id"].astype(str))
        seen_half_hashes = {_half_hash(str(t)) for t in partial["text"].tolist()}
        if config.max_docs_per_repo_basename is not None:
            for doc_id in seen_ids:
                repo_counts[_repo_basename_from_doc_id(doc_id)] += 1
        accepted = len(seen_ids)
        logger.info(
            "Resuming %s from %s accepted documents",
            config.task_id,
            f"{accepted:,}",
        )
    scanned = 0
    oversample_limit = config.n_docs * 50
    pbar = tqdm(
        total=config.n_docs,
        initial=accepted,
        desc=f"Splitting {config.task_id}",
        unit="docs",
    )
    for raw in _iter_source_rows(config):
        scanned += 1
        if scanned > oversample_limit and accepted < config.n_docs:
            raise RuntimeError(
                f"Scanned {scanned:,} rows for {config.task_id} but only accepted "
                f"{accepted:,}/{config.n_docs:,} documents."
            )
        if config.filter_fn is not None and not config.filter_fn(raw):
            continue
        mapped = config.map_row(raw) if config.map_row is not None else raw
        if mapped is None:
            continue
        text = str(mapped.get(config.text_field, "") or "")

        # Keep documents in the length band this split mode was built for.
        if config.split_mode == "code":
            n_lines = text.count("\n") + 1
            length_ok = CODE_MIN_LINES <= n_lines <= CODE_MAX_LINES
        else:
            length_ok = PROSE_MIN_CHARS <= len(text) <= PROSE_MAX_CHARS
        if not length_ok:
            continue
        if config.id_field and mapped.get(config.id_field) is not None:
            doc_id = str(mapped[config.id_field])
        else:
            doc_id = f"{config.task_id}_{scanned}"
        if doc_id in seen_ids:
            continue
        repo_base = (
            _repo_basename_from_doc_id(doc_id)
            if config.max_docs_per_repo_basename is not None
            else None
        )
        if (
            repo_base is not None
            and config.max_docs_per_repo_basename is not None
            and repo_counts[repo_base] >= config.max_docs_per_repo_basename
        ):
            continue
        # Code splits on a line boundary. Prose splits near the character midpoint.
        try:
            if config.split_mode == "code":
                left, right = bisect_code_cleanly(text)
            else:
                left, right = bisect_text_cleanly(text)
        except ValueError:
            continue
        left_stripped = left.strip()
        right_stripped = right.strip()
        if not left_stripped or not right_stripped:
            continue
        if config.split_mode == "natural_language" and (
            len(left_stripped) < PROSE_MIN_HALF_CHARS
            or len(right_stripped) < PROSE_MIN_HALF_CHARS
        ):
            continue
        longer = max(len(left_stripped), len(right_stripped))
        if (
            min(len(left_stripped), len(right_stripped)) / longer
            < MIN_HALF_BALANCE_RATIO
        ):
            continue
        left_hash = _half_hash(left)
        right_hash = _half_hash(right)
        if (
            left_hash == right_hash
            or left_hash in seen_half_hashes
            or right_hash in seen_half_hashes
        ):
            continue
        seen_ids.add(doc_id)
        seen_half_hashes.add(left_hash)
        seen_half_hashes.add(right_hash)
        if repo_base is not None:
            repo_counts[repo_base] += 1
        rows.append(
            {
                "original_document_id": doc_id,
                "document_id": f"{doc_id}_first_half",
                "text": left,
            }
        )
        rows.append(
            {
                "original_document_id": doc_id,
                "document_id": f"{doc_id}_second_half",
                "text": right,
            }
        )
        accepted += 1
        pbar.update(1)
        if accepted % 5000 == 0:
            logger.info(
                "%s accepted %s/%s after scanning %s",
                config.task_id,
                f"{accepted:,}",
                f"{config.n_docs:,}",
                f"{scanned:,}",
            )
            pd.DataFrame(rows).to_parquet(partial_path, index=False)
            logger.info(
                "Checkpointed %s documents to %s", f"{accepted:,}", partial_path
            )
        if accepted >= config.n_docs:
            break
    pbar.close()

    if accepted < config.n_docs:
        raise RuntimeError(
            f"Only accepted {accepted:,}/{config.n_docs:,} documents for {config.task_id}"
        )

    frame = pd.DataFrame(rows)
    assert len(frame) == config.n_docs * 2
    frame.to_parquet(output_path, index=False)
    partial_path.unlink(missing_ok=True)
    logger.info("Wrote %s rows to %s", f"{len(frame):,}", output_path)
    return output_path


def run_lexical_baseline(documents_parquet: Path) -> dict[str, float]:
    from embeval.tasks.paired_document_matching.lexical_baseline import (
        evaluate_paired_document_matching_lexical,
    )

    df = evaluate_paired_document_matching_lexical(
        text_parquet=documents_parquet,
        matching_depths=(1, 10, 100, 1000, 10000),
        show_progress=True,
    )
    metrics: dict[str, float] = {}
    for _, row in df.iterrows():
        depth = int(row["matched_doc_counts"])
        metrics[f"recall@{depth}"] = float(1.0 - row["error_rate"])
        metrics[f"error_rate@{depth}"] = float(row["error_rate"])
    return metrics


def write_instance_stubs(
    *,
    task_id: str,
    repo_id: str | None,
    source_license: str,
    documents_parquet: Path,
    baselines: dict[str, float] | None = None,
    revision: str | None = None,
) -> None:
    instance_dir = EVALUATIONS_ROOT / task_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    dataset_payload = {
        "task_id": task_id,
        "task_type": "paired_document_matching",
        "repo_id": repo_id,
        "revision": revision,
        "source_license": source_license,
        "files": {"documents": "documents.parquet"},
    }
    (instance_dir / "dataset.json").write_text(
        __import__("json").dumps(dataset_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if baselines is not None:
        write_json(
            instance_dir / "baselines.json",
            {
                "task_id": task_id,
                "baseline": "char_ngram_cosine",
                "n_documents": PAIRED_MATCHING_N_DOCS,
                "n_halves": PAIRED_MATCHING_N_DOCS * 2,
                "metrics": baselines,
            },
        )


def upload_instance(
    *,
    task_id: str,
    repo_id: str,
    source_license: str,
    documents_parquet: Path,
) -> str:
    instance_dir = EVALUATIONS_ROOT / task_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    return upload_private_dataset(
        repo_id=repo_id,
        local_files={"documents": documents_parquet},
        dataset_json_path=instance_dir / "dataset.json",
        task_id=task_id,
        task_type="paired_document_matching",
        source_license=source_license,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare a paired document matching instance"
    )
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--run-baseline", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main_for_config(
    config: PairedDocumentMatchingConfig, argv: list[str] | None = None
) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args(argv)
    repo_id = args.repo_id or config.repo_id
    validate_upload_args(upload=args.upload, repo_id=repo_id)
    documents_parquet = prepare_paired_document_matching(config, force=args.force)
    baselines = run_lexical_baseline(documents_parquet) if args.run_baseline else None
    revision = None
    if args.upload:
        assert repo_id is not None
        revision = upload_instance(
            task_id=config.task_id,
            repo_id=repo_id,
            source_license=config.source_license,
            documents_parquet=documents_parquet,
        )
    write_instance_stubs(
        task_id=config.task_id,
        repo_id=repo_id,
        source_license=config.source_license,
        documents_parquet=documents_parquet,
        baselines=baselines,
        revision=revision,
    )
