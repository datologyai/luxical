import logging
from dataclasses import dataclass
from multiprocessing.pool import ThreadPool
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from luxical.ngrams import (
    NgramSummary,
    capacity_limited_ngram_summary,
    space_saving_ngram_summary,
)
from luxical.tokenization import ArrowTokenizer, load_arrow_tokenizer_from_pretrained

logger = logging.getLogger(__name__)

DATASET_DIR = Path("~/Datasets/fineweb_excerpt").expanduser()
# TOKENIZER_ID = "google-bert/bert-base-uncased"
TOKENIZER_ID = "deepseek-ai/DeepSeek-V3"
NGRAM_SIZE = 4
MAX_DOCS = 1_000_000
MAX_UNIQUE_NGRAMS = 400_000_000
PARQUET_BATCH_SIZE = 1024
ROW_COUNT_WORKERS = 8
MAX_NGRAMS_PER_DOCUMENT: int | None = None
CONTINUE_AFTER_CAPACITY = False
RANDOM_SEED: int | None = None
SAMPLED_MAX_NGRAMS_PER_DOCUMENT = 300
SAMPLED_CONTINUE_AFTER_CAPACITY = False
WARMUP_VOCAB_CAP = 128


@dataclass
class StreamStats:
    docs_processed: int = 0


@dataclass(frozen=True, kw_only=True)
class BenchmarkResult:
    name: str
    docs_processed: int
    unique_ngrams_tracked: int
    total_ngrams_seen: int
    elapsed_seconds: float
    capacity_reached: bool

    @property
    def docs_per_second(self) -> float:
        return self.docs_processed / self.elapsed_seconds

    @property
    def ngrams_per_second(self) -> float:
        return self.total_ngrams_seen / self.elapsed_seconds


@dataclass(frozen=True, kw_only=True)
class StreamingBenchmarkResult:
    name: str
    docs_processed: int
    tokens_processed: int
    elapsed_seconds: float

    @property
    def docs_per_second(self) -> float:
        return self.docs_processed / self.elapsed_seconds

    @property
    def tokens_per_second(self) -> float:
        return self.tokens_processed / self.elapsed_seconds


def _count_rows_in_path(path: Path) -> int:
    with pq.ParquetFile(path) as parquet_file:
        return parquet_file.metadata.num_rows


def _find_input_paths(dataset_dir: Path) -> list[Path]:
    in_paths = sorted(dataset_dir.glob("*.parquet"))
    if not in_paths:
        raise FileNotFoundError(f"No parquet files found in {dataset_dir}.")
    return in_paths


def _count_total_rows(in_paths: list[Path]) -> int:
    with ThreadPool(processes=ROW_COUNT_WORKERS) as pool:
        row_counts = pool.imap(_count_rows_in_path, in_paths)
        return sum(
            tqdm(
                row_counts,
                total=len(in_paths),
                desc="Counting rows in input files",
                unit="file",
            )
        )


def stream_tokenized_docs(
    arrow_tokenizer: ArrowTokenizer,
    in_paths: list[Path],
    max_docs: int,
    batch_size: int,
    stats: StreamStats,
) -> Iterable[NDArray[np.uint32]]:
    with tqdm(
        total=max_docs,
        desc="Processing documents",
        unit="doc",
        unit_scale=True,
    ) as pbar:
        for in_path in in_paths:
            with pq.ParquetFile(in_path) as parquet_file:
                for batch in parquet_file.iter_batches(
                    batch_size=batch_size,
                    columns=["text"],
                ):
                    token_array = arrow_tokenizer.tokenize(
                        batch.column(0), add_special_tokens=False
                    )
                    token_ndarrays = token_array.to_numpy(zero_copy_only=False)
                    for doc_tokens in token_ndarrays:
                        if stats.docs_processed >= max_docs:
                            return
                        stats.docs_processed += 1
                        pbar.update()
                        yield doc_tokens


def warm_up_summarizers() -> None:
    warmup_docs = [np.array([1, 2, 3, 4, 5, 6], dtype=np.uint32)]
    space_saving_ngram_summary(
        warmup_docs,
        max_ngram_length=NGRAM_SIZE,
        num_top_items=WARMUP_VOCAB_CAP,
    )
    capacity_limited_ngram_summary(
        warmup_docs,
        max_ngram_length=NGRAM_SIZE,
        max_unique_ngrams=WARMUP_VOCAB_CAP,
        max_ngrams_per_document=MAX_NGRAMS_PER_DOCUMENT,
        continue_after_capacity=CONTINUE_AFTER_CAPACITY,
        random_seed=RANDOM_SEED,
    )


def run_benchmark(
    *,
    name: str,
    summarize: Callable[[Iterable[NDArray[np.uint32]]], NgramSummary[np.uint32]],
    arrow_tokenizer: ArrowTokenizer,
    in_paths: list[Path],
    max_docs: int,
) -> BenchmarkResult:
    logger.info(f"Starting benchmark for {name} on up to {max_docs:,d} documents.")
    stats = StreamStats()
    doc_stream = stream_tokenized_docs(
        arrow_tokenizer=arrow_tokenizer,
        in_paths=in_paths,
        max_docs=max_docs,
        batch_size=PARQUET_BATCH_SIZE,
        stats=stats,
    )
    start_time = perf_counter()
    with logging_redirect_tqdm():
        summary = summarize(doc_stream)
    elapsed_seconds = perf_counter() - start_time
    result = BenchmarkResult(
        name=name,
        docs_processed=stats.docs_processed,
        unique_ngrams_tracked=summary.ngrams.shape[0],
        total_ngrams_seen=int(summary.total_ngrams_seen),
        elapsed_seconds=elapsed_seconds,
        capacity_reached=summary.ngrams.shape[0] == MAX_UNIQUE_NGRAMS,
    )
    logger.info(
        f"Finished benchmark for {name}: elapsed={result.elapsed_seconds:,.2f}s "
        f"docs={result.docs_processed:,d} "
        f"ngrams_seen={result.total_ngrams_seen:,d} "
        f"unique_ngrams={result.unique_ngrams_tracked:,d} "
        f"capacity_reached={result.capacity_reached}"
    )
    return result


def run_streaming_benchmark(
    *,
    name: str,
    arrow_tokenizer: ArrowTokenizer,
    in_paths: list[Path],
    max_docs: int,
) -> StreamingBenchmarkResult:
    logger.info(f"Starting benchmark for {name} on up to {max_docs:,d} documents.")
    stats = StreamStats()
    doc_stream = stream_tokenized_docs(
        arrow_tokenizer=arrow_tokenizer,
        in_paths=in_paths,
        max_docs=max_docs,
        batch_size=PARQUET_BATCH_SIZE,
        stats=stats,
    )
    start_time = perf_counter()
    with logging_redirect_tqdm():
        tokens_processed = sum(len(doc_tokens) for doc_tokens in doc_stream)
    elapsed_seconds = perf_counter() - start_time
    result = StreamingBenchmarkResult(
        name=name,
        docs_processed=stats.docs_processed,
        tokens_processed=tokens_processed,
        elapsed_seconds=elapsed_seconds,
    )
    logger.info(
        f"Finished benchmark for {name}: elapsed={result.elapsed_seconds:,.2f}s "
        f"docs={result.docs_processed:,d} "
        f"tokens={result.tokens_processed:,d}"
    )
    return result


def log_streaming_benchmark_result(result: StreamingBenchmarkResult) -> None:
    logger.info(
        f"{result.name}: elapsed={result.elapsed_seconds:,.2f}s "
        f"docs={result.docs_processed:,d} "
        f"docs_per_sec={result.docs_per_second:,.1f} "
        f"tokens={result.tokens_processed:,d} "
        f"tokens_per_sec={result.tokens_per_second:,.0f}"
    )


def log_benchmark_results(results: list[BenchmarkResult]) -> None:
    for result in results:
        logger.info(
            f"{result.name}: elapsed={result.elapsed_seconds:,.2f}s "
            f"docs={result.docs_processed:,d} "
            f"docs_per_sec={result.docs_per_second:,.1f} "
            f"ngrams_seen={result.total_ngrams_seen:,d} "
            f"ngrams_per_sec={result.ngrams_per_second:,.0f} "
            f"unique_ngrams={result.unique_ngrams_tracked:,d} "
            f"capacity_reached={result.capacity_reached}"
        )

    if len(results) >= 2:
        baseline = results[0]
        for contender in results[1:]:
            if baseline.docs_processed == contender.docs_processed:
                logger.info(
                    f"{contender.name} speedup vs {baseline.name}: "
                    f"{baseline.elapsed_seconds / contender.elapsed_seconds:.2f}x"
                )
            else:
                logger.info(
                    f"Skipping elapsed-time speedup comparison for {contender.name} "
                    f"because {baseline.name} processed {baseline.docs_processed:,d} "
                    f"docs while {contender.name} processed "
                    f"{contender.docs_processed:,d} docs."
                )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    in_paths = _find_input_paths(DATASET_DIR)
    total_rows = _count_total_rows(in_paths)
    effective_doc_limit = min(MAX_DOCS, total_rows)
    logger.info(
        f"Benchmarking on {effective_doc_limit:,d} documents from {DATASET_DIR} "
        f"with ngram_size={NGRAM_SIZE}, vocab_cap={MAX_UNIQUE_NGRAMS:,d}, "
        f"max_ngrams_per_document={MAX_NGRAMS_PER_DOCUMENT}, "
        f"continue_after_capacity={CONTINUE_AFTER_CAPACITY}."
    )

    arrow_tokenizer = load_arrow_tokenizer_from_pretrained(TOKENIZER_ID)
    warm_up_summarizers()

    streaming_result = run_streaming_benchmark(
        name="stream_tokenized_docs_only",
        arrow_tokenizer=arrow_tokenizer,
        in_paths=in_paths,
        max_docs=effective_doc_limit,
    )
    log_streaming_benchmark_result(streaming_result)

    results = [
        # run_benchmark(
        #     name="space_saving",
        #     summarize=lambda docs: space_saving_ngram_summary(
        #         docs,
        #         max_ngram_length=NGRAM_SIZE,
        #         num_top_items=MAX_UNIQUE_NGRAMS,
        #     ),
        #     arrow_tokenizer=arrow_tokenizer,
        #     in_paths=in_paths,
        #     max_docs=effective_doc_limit,
        # ),
        run_benchmark(
            name="capacity_limited",
            summarize=lambda docs: capacity_limited_ngram_summary(
                docs,
                max_ngram_length=NGRAM_SIZE,
                max_unique_ngrams=MAX_UNIQUE_NGRAMS,
                max_ngrams_per_document=MAX_NGRAMS_PER_DOCUMENT,
                continue_after_capacity=CONTINUE_AFTER_CAPACITY,
                random_seed=RANDOM_SEED,
            ),
            arrow_tokenizer=arrow_tokenizer,
            in_paths=in_paths,
            max_docs=effective_doc_limit,
        ),
        run_benchmark(
            name="capacity_limited_sampled_continue",
            summarize=lambda docs: capacity_limited_ngram_summary(
                docs,
                max_ngram_length=NGRAM_SIZE,
                max_unique_ngrams=MAX_UNIQUE_NGRAMS,
                max_ngrams_per_document=SAMPLED_MAX_NGRAMS_PER_DOCUMENT,
                continue_after_capacity=SAMPLED_CONTINUE_AFTER_CAPACITY,
                random_seed=RANDOM_SEED,
            ),
            arrow_tokenizer=arrow_tokenizer,
            in_paths=in_paths,
            max_docs=effective_doc_limit,
        ),
    ]
    log_benchmark_results(results)


if __name__ == "__main__":
    main()
