"""Cache FineWeb texts, teacher embeddings, and the FineWeb-Edu split.

Teachers are Luxical One and MongoDB's multi-task LEAF model (mdbr-leaf-mt).
Training texts are the first 200,000 documents of FineWeb sample-10BT.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from safetensors.torch import load_file
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from luxical import load_model
from luxical.model import LuxicalEmbeddingModel
from common import (
    FINEWEB_DOCUMENT_COUNT,
    edu_split_path,
    leaf_embeddings_path,
    load_texts,
    luxical_one_checkpoint_path,
    luxical_one_embeddings_path,
    texts_path,
)

logger = logging.getLogger(__name__)

FINEWEB_REPO = "HuggingFaceFW/fineweb"
FINEWEB_CONFIG_PATH = "sample/10BT"
FINEWEB_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"
STREAM_LOG_EVERY = 10_000

LUXICAL_EMBED_BATCH_SIZE = 4096

LEAF_MT_REPO = "MongoDB/mdbr-leaf-mt"
LEAF_MAX_LENGTH = 512
LEAF_EMBED_BATCH_SIZE = 32

EDU_DATASET = "HuggingFaceFW/fineweb-edu-llama3-annotations"
EDU_POSITIVE_MIN_SCORE = 3
EDU_TEST_FRACTION = 0.1
EDU_SPLIT_SEED = 42


def prepare_fineweb_texts(document_count: int = FINEWEB_DOCUMENT_COUNT) -> list[str]:
    """Stream the first FineWeb sample-10BT documents at a pinned revision."""
    cached = texts_path()
    if cached.exists():
        logger.info("Loading cached FineWeb texts from %s", cached)
        return load_texts()

    from datasets import load_dataset
    from huggingface_hub import HfApi

    # Resolving the FineWeb config walks the full crawl and the Hub API times out.
    parquet_paths = sorted(
        item.path
        for item in HfApi().list_repo_tree(
            FINEWEB_REPO,
            repo_type="dataset",
            revision=FINEWEB_REVISION,
            path_in_repo=FINEWEB_CONFIG_PATH,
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
        split="train",
        streaming=True,
    )
    texts: list[str] = []
    for row in dataset:
        text = row["text"]
        if not isinstance(text, str):
            raise TypeError(f"FineWeb text at row {len(texts)} is {type(text)}")
        texts.append(text)
        if len(texts) % STREAM_LOG_EVERY == 0:
            logger.info("Streamed %s FineWeb documents", f"{len(texts):,}")
        if len(texts) == document_count:
            break
    if len(texts) != document_count:
        raise RuntimeError(f"FineWeb ended after {len(texts)} documents")
    pq.write_table(pa.table({"text": pa.array(texts)}), cached)
    logger.info("Cached FineWeb texts at %s", cached)
    return texts


def load_cached_matrix(path: Path, rows: int) -> NDArray[np.float32] | None:
    if not path.exists():
        return None
    matrix = np.load(path)
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.dtype != np.float32:
        logger.info(
            "Ignoring cached embeddings %s with shape %s; expected %s rows",
            path.name,
            matrix.shape,
            f"{rows:,}",
        )
        return None
    logger.info("Loading cached embeddings %s %s", path.name, matrix.shape)
    return matrix


def embed_with_luxical_one(
    model: LuxicalEmbeddingModel, texts: Sequence[str]
) -> NDArray[np.float32]:
    cached = luxical_one_embeddings_path()
    loaded = load_cached_matrix(cached, len(texts))
    if loaded is not None:
        return loaded
    logger.info("Embedding %s documents with Luxical One", f"{len(texts):,}")
    embeddings = model.batch_embed_texts(
        texts, batch_size=LUXICAL_EMBED_BATCH_SIZE, progress_bars=True
    )
    np.save(cached, embeddings)
    return embeddings


def leaf_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def embed_with_leaf_mt(texts: Sequence[str]) -> NDArray[np.float32]:
    """Encode documents with mdbr-leaf-mt without sentence-transformers.

    The published stack is mean pooling over the 384-d BERT, then a bias-free
    384 to 1024 projection. Document prompts are empty, so the raw text is the input.
    """
    cached = leaf_embeddings_path()
    loaded = load_cached_matrix(cached, len(texts))
    if loaded is not None:
        return loaded

    from huggingface_hub import hf_hub_download

    logger.info("Loading %s", LEAF_MT_REPO)
    tokenizer = AutoTokenizer.from_pretrained(LEAF_MT_REPO)
    encoder = AutoModel.from_pretrained(LEAF_MT_REPO)
    dense_path = hf_hub_download(LEAF_MT_REPO, "2_Dense/model.safetensors")
    projection = load_file(dense_path)["linear.weight"]
    device = leaf_device()
    encoder.eval()
    encoder.to(device)
    projection = projection.to(device)
    logger.info(
        "Embedding %s documents with LEAF on %s", f"{len(texts):,}", device.type
    )

    rows: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), LEAF_EMBED_BATCH_SIZE), desc="LEAF"):
            batch = list(texts[start : start + LEAF_EMBED_BATCH_SIZE])
            tokens = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=LEAF_MAX_LENGTH,
            )
            tokens = {name: value.to(device) for name, value in tokens.items()}
            hidden = encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            projected = F.normalize(pooled @ projection.T, dim=-1)
            rows.append(projected.float().cpu().numpy())
    embeddings = np.concatenate(rows, axis=0)
    np.save(cached, embeddings)
    return embeddings


def prepare_fineweb_edu_split() -> None:
    """Stratified 10% holdout. Scores at or above 3 are the positive class.

    That cutoff matches the FineWeb-Edu filter and eval_on_fineweb_edu.ipynb.
    """
    if edu_split_path("train").exists() and edu_split_path("test").exists():
        logger.info("FineWeb-Edu split already cached")
        return

    from datasets import load_dataset

    logger.info("Loading %s", EDU_DATASET)
    frame = load_dataset(EDU_DATASET, split="train").to_pandas()
    texts = frame["text"].tolist()
    scores = frame["score"].to_numpy()
    text_train, text_test, score_train, score_test = train_test_split(
        texts,
        scores,
        test_size=EDU_TEST_FRACTION,
        random_state=EDU_SPLIT_SEED,
        stratify=scores,
    )
    labels_train = (np.asarray(score_train) >= EDU_POSITIVE_MIN_SCORE).astype(
        np.float32
    )
    labels_test = (np.asarray(score_test) >= EDU_POSITIVE_MIN_SCORE).astype(np.float32)
    _write_text_labels(edu_split_path("train"), text_train, labels_train)
    _write_text_labels(edu_split_path("test"), text_test, labels_test)
    logger.info(
        "FineWeb-Edu split: %s train, %s test, positive rate %.3f",
        f"{len(text_train):,}",
        f"{len(text_test):,}",
        float(labels_train.mean()),
    )


def _write_text_labels(
    path: Path, texts: Sequence[str], labels: NDArray[np.float32]
) -> None:
    table = pa.table(
        {
            "text": pa.array(list(texts)),
            "label": pa.array(np.ascontiguousarray(labels), type=pa.float32()),
        }
    )
    pq.write_table(table, path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    started = perf_counter()
    texts = prepare_fineweb_texts()
    luxical_path = luxical_one_checkpoint_path()
    logger.info("Loading Luxical One from %s", luxical_path)
    luxical_one = embed_with_luxical_one(load_model(luxical_path), texts)
    leaf_mt = embed_with_leaf_mt(texts)
    if luxical_one.shape[0] != leaf_mt.shape[0]:
        raise ValueError("Teacher embeddings cover different documents.")
    prepare_fineweb_edu_split()
    elapsed = perf_counter() - started
    logger.info("step_1_prepare_data finished in %.1f seconds", elapsed)


if __name__ == "__main__":
    main()
