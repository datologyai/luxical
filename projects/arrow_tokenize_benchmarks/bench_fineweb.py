"""Time tokenization of the first 100,000 docs of FineWeb sample-10BT.

Streams HuggingFaceFW/fineweb config ``sample-10BT`` split ``train``.
The timer covers tokenization only, after a one-row warmup, in a fresh
process. ``RAYON_NUM_THREADS=1`` is the one-thread measurement; leaving it
unset uses the default pool.

Two implementations share that input:

- ``ArrowTokenizer.tokenize`` in this environment.
- ``tokenizers.Tokenizer.encode_batch`` from a 1.0.0-rc.3 interpreter, reading
  each ``Encoding.ids_array`` (a uint32 numpy array) rather than ``.ids``.
  That library sizes its own pool from ``available_parallelism`` and does not
  read ``RAYON_NUM_THREADS``, so it is timed once. Pass
  ``--encode-batch-python`` to include it; omitting the flag times
  ``ArrowTokenizer`` only.

``--baseline-python`` times a second ``arrow_tokenize`` build on the same
texts. Token-id hashes must match across arrow builds and the encode_batch path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import pyarrow as pa
import pyarrow.ipc as ipc


class _Pass(TypedDict):
    elapsed_seconds: float
    token_count: int
    ids_sha256: str
    encode_seconds: NotRequired[float]
    ids_array_seconds: NotRequired[float]


class _Timing(TypedDict):
    repeats: int
    token_count: int
    median_elapsed_seconds: float
    tokens_per_sec: float
    elapsed_seconds: list[float]
    encode_seconds: NotRequired[list[float]]
    ids_array_seconds: NotRequired[list[float]]


FINEWEB_REPO = "HuggingFaceFW/fineweb"
FINEWEB_CONFIG = "sample-10BT"
FINEWEB_SPLIT = "train"
FINEWEB_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
FINEWEB_DOCUMENT_COUNT = 100_000
STREAM_PROGRESS_EVERY = 100_000
TIMING_REPEATS = 1
ADD_SPECIAL_TOKENS = False

SPEED_TOKENIZERS: dict[str, str] = {
    "bert-base-uncased": "google-bert/bert-base-uncased",
    "deepseek-v4": "deepseek-ai/DeepSeek-V4-Flash",
}


def load_fineweb_texts(document_count: int = FINEWEB_DOCUMENT_COUNT) -> list[str]:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    # List only sample/10BT. Resolving the dataset config walks the full
    # crawl and the Hub tree API times out.
    parquet_paths = sorted(
        item.path
        for item in HfApi().list_repo_tree(
            FINEWEB_REPO,
            repo_type="dataset",
            revision=FINEWEB_REVISION,
            path_in_repo="sample/10BT",
            recursive=True,
        )
        if item.path.endswith(".parquet")
    )
    dataset = load_dataset(
        "parquet",
        data_files=[
            f"hf://datasets/{FINEWEB_REPO}@{FINEWEB_REVISION}/{path}"
            for path in parquet_paths
        ],
        split=FINEWEB_SPLIT,
        streaming=True,
    )
    texts: list[str] = []
    rows = cast(Iterable[Mapping[str, object]], dataset)
    for row in rows:
        text = row["text"]
        if not isinstance(text, str):
            raise TypeError(f"FineWeb text at row {len(texts)} is {type(text)}")
        texts.append(text)
        if len(texts) % STREAM_PROGRESS_EVERY == 0:
            print(f"  streamed {len(texts):,} documents", flush=True)
        if len(texts) == document_count:
            return texts
    raise RuntimeError(f"FineWeb ended after {len(texts)} documents")


def machine_label() -> str:
    if platform.system() == "Darwin":
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if brand:
            return brand
    return platform.processor() or platform.machine()


def _write_texts(path: Path, texts: list[str]) -> None:
    table = pa.table({"text": pa.array(texts, type=pa.string())})
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def _read_texts(path: Path) -> pa.StringArray:
    with pa.memory_map(str(path), "r") as source:
        array = ipc.open_file(source).read_all().column("text").chunk(0)
    if not isinstance(array, pa.StringArray):
        raise TypeError(f"Expected a StringArray, got {type(array)}")
    return array


def _ids_sha256(array: pa.LargeListArray) -> str:
    data = array.values.buffers()[1]
    if data is None:
        raise ValueError("Token id buffer is missing")
    return hashlib.sha256(data.to_pybytes()).hexdigest()


def _time_once(texts_path: Path, tokenizer_json: Path) -> None:
    from arrow_tokenize import ArrowTokenizer

    array = _read_texts(texts_path)
    tokenizer = ArrowTokenizer(tokenizer_json.read_text(encoding="utf-8"))
    tokenizer.tokenize(array.slice(0, 1), add_special_tokens=ADD_SPECIAL_TOKENS)
    started = time.perf_counter()
    encoded = tokenizer.tokenize(array, add_special_tokens=ADD_SPECIAL_TOKENS)
    elapsed = time.perf_counter() - started
    if not isinstance(encoded, pa.LargeListArray):
        raise TypeError(f"Expected a LargeListArray, got {type(encoded)}")
    json.dump(
        {
            "elapsed_seconds": elapsed,
            "token_count": len(encoded.values),
            "ids_sha256": _ids_sha256(encoded),
        },
        sys.stdout,
    )
    sys.stdout.write("\n")


def _time_once_encode_batch(texts_path: Path, tokenizer_json: Path) -> None:
    """Time ``encode_batch`` and the numpy ``ids_array`` copies it returns.

    The string list is built before the timer. Special tokens stay off and
    padding is disabled, matching ``ArrowTokenizer.tokenize``. The timed region
    is ``encode_batch`` plus reading each ``ids_array``. The hash covers the
    concatenated uint32 ids in row order, the same bytes as the Arrow values
    buffer.
    """
    import numpy as np
    from tokenizers import Tokenizer

    texts = _read_texts(texts_path).to_pylist()
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    tokenizer.encode_batch(
        texts[:1], add_special_tokens=ADD_SPECIAL_TOKENS, padding=None
    )
    started = time.perf_counter()
    encodings = tokenizer.encode_batch(
        texts, add_special_tokens=ADD_SPECIAL_TOKENS, padding=None
    )
    encoded_at = time.perf_counter()
    id_rows = [encoding.ids_array for encoding in encodings]
    elapsed = time.perf_counter() - started
    encode_seconds = encoded_at - started
    ids_array_seconds = elapsed - encode_seconds
    digest = hashlib.sha256()
    token_count = 0
    for ids in id_rows:
        row = np.ascontiguousarray(ids, dtype=np.uint32)
        token_count += int(row.shape[0])
        digest.update(row.tobytes())
    json.dump(
        {
            "elapsed_seconds": elapsed,
            "encode_seconds": encode_seconds,
            "ids_array_seconds": ids_array_seconds,
            "token_count": token_count,
            "ids_sha256": digest.hexdigest(),
        },
        sys.stdout,
    )
    sys.stdout.write("\n")


def _run_once(
    python: str,
    texts_path: Path,
    tokenizer_json: Path,
    threads: int,
    command: str,
) -> _Pass:
    env = os.environ.copy()
    if threads > 0:
        env["RAYON_NUM_THREADS"] = str(threads)
    else:
        env.pop("RAYON_NUM_THREADS", None)
    completed = subprocess.run(
        [
            python,
            str(Path(__file__).resolve()),
            command,
            "--texts",
            str(texts_path),
            "--tokenizer-json",
            str(tokenizer_json),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or completed.stdout)
    payload = json.loads(completed.stdout)
    result: _Pass = {
        "elapsed_seconds": float(payload["elapsed_seconds"]),
        "token_count": int(payload["token_count"]),
        "ids_sha256": str(payload["ids_sha256"]),
    }
    if "encode_seconds" in payload:
        result["encode_seconds"] = float(payload["encode_seconds"])
        result["ids_array_seconds"] = float(payload["ids_array_seconds"])
    return result


def _measure(
    python: str,
    texts_path: Path,
    tokenizer_json: Path,
    threads: int,
    command: str = "time-once",
) -> tuple[_Timing, str]:
    passes = [
        _run_once(python, texts_path, tokenizer_json, threads, command)
        for _ in range(TIMING_REPEATS)
    ]
    hashes = {pass_["ids_sha256"] for pass_ in passes}
    counts = {pass_["token_count"] for pass_ in passes}
    if len(hashes) != 1 or len(counts) != 1:
        raise RuntimeError(f"Unstable tokenization: hashes={hashes} counts={counts}")
    elapsed = [pass_["elapsed_seconds"] for pass_ in passes]
    token_count = passes[0]["token_count"]
    median_elapsed = statistics.median(elapsed)
    timing: _Timing = {
        "repeats": len(passes),
        "token_count": token_count,
        "median_elapsed_seconds": median_elapsed,
        "tokens_per_sec": token_count / median_elapsed,
        "elapsed_seconds": elapsed,
    }
    if "encode_seconds" in passes[0]:
        timing["encode_seconds"] = [pass_["encode_seconds"] for pass_ in passes]
        timing["ids_array_seconds"] = [pass_["ids_array_seconds"] for pass_ in passes]
    return timing, hashes.pop()


def _installed_version(python: str) -> str:
    completed = subprocess.run(
        [python, "-c", "import arrow_tokenize; print(arrow_tokenize.__version__)"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)
    return completed.stdout.strip()


def _tokenizers_version(python: str) -> str:
    completed = subprocess.run(
        [python, "-c", "import tokenizers; print(tokenizers.__version__)"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or completed.stdout)
    return completed.stdout.strip()


def _tokenizer_json(repo_id: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json"))


def _time_model(
    name: str,
    repo_id: str,
    texts_path: Path,
    baseline_python: str | None,
    encode_batch_python: str | None,
) -> dict[str, object]:
    tokenizer_json = _tokenizer_json(repo_id)
    report: dict[str, object] = {"repo": repo_id}
    token_count: int | None = None
    ids_sha256: str | None = None
    for threads, key in ((1, "single_thread"), (0, "multi_thread")):
        measured, measured_hash = _measure(
            sys.executable, texts_path, tokenizer_json, threads
        )
        entry: dict[str, object] = {"measured": measured}
        speedup: float | None = None
        if baseline_python is not None:
            baseline, baseline_hash = _measure(
                baseline_python, texts_path, tokenizer_json, threads
            )
            if baseline_hash != measured_hash:
                raise RuntimeError(
                    f"{name} {key} token ids differ "
                    f"({measured_hash} vs {baseline_hash})"
                )
            entry["baseline"] = baseline
            speedup = measured["tokens_per_sec"] / baseline["tokens_per_sec"]
            entry["speedup"] = speedup
        if token_count is None:
            token_count = measured["token_count"]
            ids_sha256 = measured_hash
        suffix = "" if speedup is None else f" speedup={speedup:.2f}x"
        print(
            f"{name} {key} arrow: {measured['tokens_per_sec']:,.0f} tok/s "
            f"({token_count:,} tokens){suffix}",
            flush=True,
        )
        report[key] = entry
    if encode_batch_python is not None:
        # tokenizers 1.0 builds its pool from available_parallelism and ignores
        # RAYON_NUM_THREADS, so this is one measurement, not a one-thread cell.
        encoded, encoded_hash = _measure(
            encode_batch_python,
            texts_path,
            tokenizer_json,
            0,
            "time-once-encode-batch",
        )
        if encoded_hash != ids_sha256 or encoded["token_count"] != token_count:
            raise RuntimeError(
                f"{name} encode_batch ids differ "
                f"(arrow {ids_sha256} {token_count} tokens, "
                f"encode_batch {encoded_hash} {encoded['token_count']} tokens)"
            )
        arrow_default = cast(dict[str, _Timing], report["multi_thread"])["measured"]
        report["encode_batch"] = encoded
        report["encode_batch_over_arrow_default_pool"] = (
            encoded["tokens_per_sec"] / arrow_default["tokens_per_sec"]
        )
        print(
            f"{name} encode_batch: {encoded['tokens_per_sec']:,.0f} tok/s "
            f"({report['encode_batch_over_arrow_default_pool']:.2f}x arrow default pool)",
            flush=True,
        )
    report["token_count"] = token_count
    report["ids_sha256"] = ids_sha256
    return report


def _run(
    baseline_python: str | None,
    encode_batch_python: str | None,
    output: Path | None,
) -> None:
    from arrow_tokenize import __version__ as arrow_tokenize_version

    print(
        f"Streaming {FINEWEB_DOCUMENT_COUNT} documents from "
        f"{FINEWEB_REPO} {FINEWEB_CONFIG}",
        flush=True,
    )
    texts = load_fineweb_texts()
    document_count = len(texts)
    utf8_byte_count = sum(len(text.encode("utf-8")) for text in texts)
    print(
        f"Loaded {document_count:,} documents, {utf8_byte_count:,} UTF-8 bytes",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        texts_path = Path(temp_dir) / "fineweb.arrow"
        _write_texts(texts_path, texts)
        del texts
        report: dict[str, object] = {
            "dataset": {
                "repo": FINEWEB_REPO,
                "config": FINEWEB_CONFIG,
                "split": FINEWEB_SPLIT,
                "revision": FINEWEB_REVISION,
                "document_count": document_count,
                "utf8_byte_count": utf8_byte_count,
            },
            "machine": machine_label(),
            "add_special_tokens": ADD_SPECIAL_TOKENS,
            "arrow_tokenize": arrow_tokenize_version,
        }
        if baseline_python is not None:
            report["baseline_arrow_tokenize"] = _installed_version(baseline_python)
        if encode_batch_python is not None:
            report["encode_batch_tokenizers"] = _tokenizers_version(encode_batch_python)
            report["encode_batch_pool"] = "available_parallelism"
        models: dict[str, object] = {}
        for name, repo_id in SPEED_TOKENIZERS.items():
            print(f"Timing {name} ({repo_id})", flush=True)
            models[name] = _time_model(
                name, repo_id, texts_path, baseline_python, encode_batch_python
            )
        report["models"] = models
    rendered = json.dumps(report, indent=2) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--baseline-python")
    run_parser.add_argument(
        "--encode-batch-python",
        help="Python whose tokenizers package is 1.0.0-rc.3. Omit to skip.",
    )
    run_parser.add_argument("--output", type=Path)
    once_parser = subparsers.add_parser("time-once")
    once_parser.add_argument("--texts", type=Path, required=True)
    once_parser.add_argument("--tokenizer-json", type=Path, required=True)
    encode_parser = subparsers.add_parser("time-once-encode-batch")
    encode_parser.add_argument("--texts", type=Path, required=True)
    encode_parser.add_argument("--tokenizer-json", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        _run(args.baseline_python, args.encode_batch_python, args.output)
    elif args.command == "time-once":
        _time_once(args.texts, args.tokenizer_json)
    elif args.command == "time-once-encode-batch":
        _time_once_encode_batch(args.texts, args.tokenizer_json)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
