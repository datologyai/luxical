from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from luxical.checkpoints import load_model
from luxical.model import LuxicalEmbeddingModel
from projects.huggingface_integration.luxical_hf_wrapper import load_from_huggingface

DEFAULT_HF_MODEL = "datologyai/luxical-one"
DEFAULT_SAMPLE_TEXTS = (
    "Luxical embeddings are sparse at the input and dense at the output.",
    "Torch now powers the sparse to dense runtime.",
    "This script checks legacy checkpoint compatibility.",
)
DEFAULT_ATOL = 1e-6
DEFAULT_RTOL = 1e-5


def _load_native_model_from_huggingface_weights(
    model_name_or_path: str,
) -> LuxicalEmbeddingModel:
    return load_from_huggingface(model_name_or_path)


def _load_native_model_from_legacy_npz(path: str | Path) -> LuxicalEmbeddingModel:
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Legacy checkpoint not found at {checkpoint_path}.")
    if checkpoint_path.suffix != ".npz":
        raise ValueError(
            f"Expected a legacy `.npz` checkpoint, got {checkpoint_path.suffix!r}."
        )
    return load_model(checkpoint_path)


def _validate_models_match(
    hf_model: LuxicalEmbeddingModel,
    npz_model: LuxicalEmbeddingModel,
    sample_texts: Sequence[str],
    *,
    rtol: float,
    atol: float,
) -> None:
    hf_embeddings = hf_model.batch_embed_texts(sample_texts)
    npz_embeddings = npz_model.batch_embed_texts(sample_texts)
    np.testing.assert_allclose(hf_embeddings, npz_embeddings, rtol=rtol, atol=atol)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate that the current Luxical code can still load Luxical One from "
            "legacy Hugging Face weights and a legacy native `.npz` checkpoint."
        )
    )
    parser.add_argument(
        "--hf-model",
        type=str,
        default=DEFAULT_HF_MODEL,
        help="Hugging Face model id or local export directory for Luxical One.",
    )
    parser.add_argument(
        "--legacy-npz",
        type=str,
        required=True,
        help="Path to the legacy native `.npz` Luxical One checkpoint.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_RTOL,
        help="Relative tolerance for output comparison.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=DEFAULT_ATOL,
        help="Absolute tolerance for output comparison.",
    )
    args = parser.parse_args()

    hf_model = _load_native_model_from_huggingface_weights(args.hf_model)
    npz_model = _load_native_model_from_legacy_npz(args.legacy_npz)

    _validate_models_match(
        hf_model,
        npz_model,
        DEFAULT_SAMPLE_TEXTS,
        rtol=args.rtol,
        atol=args.atol,
    )

    print(f"Hugging Face checkpoint loaded: {args.hf_model}")
    print(
        f"Legacy native checkpoint loaded: {Path(args.legacy_npz).expanduser().resolve()}"
    )
    print(
        f"Embedding dimension: {hf_model.dense_projector.output_dim} | "
        f"Input dimension: {hf_model.dense_projector.input_dim}"
    )
    print("Legacy Luxical One compatibility check passed.")


if __name__ == "__main__":
    main()
