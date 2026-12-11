"""Shared paths for the multi-teacher distillation example."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from luxical.misc_utils import find_project_root

FINEWEB_DOCUMENT_COUNT = 200_000
TEACHER_WEIGHTS = {"luxical_one": 1.0, "leaf_mt": 1.0}
LUXICAL_ONE_REPO = "datologyai/luxical-one"
LUXICAL_ONE_FILENAME = "luxical_one_rc4.npz"


def cache_dir() -> Path:
    path = find_project_root() / "data" / "multi_teacher_distillation_example"
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir() -> Path:
    path = Path(__file__).resolve().parent / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def texts_path() -> Path:
    return cache_dir() / f"fineweb_{FINEWEB_DOCUMENT_COUNT}.parquet"


def luxical_one_checkpoint_path() -> Path:
    """Return a `.npz` path for Luxical One.

    Hugging Face stores the download as an extensionless blob, and `load_model`
    only treats a file as a legacy checkpoint when its path ends in `.npz`.
    """
    destination = cache_dir() / LUXICAL_ONE_FILENAME
    # `load_model` resolves symlinks before checking the suffix, so the Hub blob
    # path would no longer look like a legacy `.npz` checkpoint.
    if destination.is_symlink() or not destination.is_file():
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(LUXICAL_ONE_REPO, LUXICAL_ONE_FILENAME)
        destination.unlink(missing_ok=True)
        shutil.copyfile(downloaded, destination)
    return destination


def luxical_one_embeddings_path() -> Path:
    return cache_dir() / "luxical_one_fineweb.npy"


def leaf_embeddings_path() -> Path:
    return cache_dir() / "leaf_mt_fineweb.npy"


def edu_split_path(split: str) -> Path:
    return cache_dir() / f"fineweb_edu_{split}.parquet"


def load_texts() -> list[str]:
    table = pq.read_table(texts_path(), columns=["text"])
    return table.column("text").to_pylist()


def load_teacher_matrix(path: Path) -> NDArray[np.float32]:
    matrix = np.load(path)
    if matrix.ndim != 2 or matrix.dtype != np.float32:
        raise ValueError(f"{path} has shape {matrix.shape} and dtype {matrix.dtype}")
    return matrix


def load_edu_split(split: str) -> tuple[list[str], NDArray[np.float32]]:
    table = pq.read_table(edu_split_path(split), columns=["text", "label"])
    texts = table.column("text").to_pylist()
    labels = np.asarray(
        table.column("label").to_numpy(zero_copy_only=False), dtype=np.float32
    )
    return texts, labels
