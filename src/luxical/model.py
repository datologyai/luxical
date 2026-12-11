from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pyarrow as pa
import torch
from numpy.typing import NDArray
from torch import Tensor
from tqdm.auto import tqdm

from luxical.lexical_features import LexicalFeatureExtractor
from luxical.sparse_to_dense import ShardedCsrBatch, SparseToDenseNetwork
from luxical.thermal import ThermalEmbeddingLayout, combine_thermal_bands
from luxical.tokenization import ArrowTokenizer


@dataclass(frozen=True)
class LuxicalEmbeddingModel:
    """
    A LuxicalEmbeddingModel contains the full state needed for end-to-end text
    embedding via tokenization, ngram tf-idf feature extraction, and dense projection.
    """

    tokenizer: ArrowTokenizer
    lexical_feature_extractor: LexicalFeatureExtractor
    dense_projector: SparseToDenseNetwork
    thermal_layout: ThermalEmbeddingLayout | None = None

    def __post_init__(self) -> None:
        if (
            self.thermal_layout is not None
            and self.thermal_layout.embedding_dim != self.dense_projector.output_dim
        ):
            raise ValueError(
                "Thermal layout dimension must match the model output dimension."
            )

    def __repr__(self) -> str:
        return (
            "LuxicalEmbeddingModel(\n"
            f"  tokenizer={self.tokenizer!r},\n"
            f"  lexical_feature_extractor={self.lexical_feature_extractor!r},\n"
            f"  dense_projector={self.dense_projector!r},\n"
            f"  thermal_layout={self.thermal_layout!r},\n"
            ")"
        )

    @property
    def embedding_dim(self) -> int:
        return self.dense_projector.output_dim

    @property
    def vocab_size(self) -> int:
        return int(self.lexical_feature_extractor.vocabulary_ngrams.shape[0])

    @property
    def max_ngram_length(self) -> int:
        return self.lexical_feature_extractor.max_ngram_length

    @property
    def device(self) -> torch.device:
        return self.dense_projector.device

    def to(self, device: torch.device | str) -> LuxicalEmbeddingModel:
        self.dense_projector.to(device)
        return self

    def eval(self) -> LuxicalEmbeddingModel:
        self.dense_projector.eval()
        return self

    def train(self, mode: bool = True) -> LuxicalEmbeddingModel:
        self.dense_projector.train(mode)
        return self

    def tokenize(
        self,
        texts: pa.StringArray | Sequence[str],
    ) -> Sequence[NDArray[np.uint32]]:
        text_array = (
            texts
            if isinstance(texts, pa.StringArray)
            else pa.array(texts, type=pa.string())
        )
        token_array = self.tokenizer.tokenize(text_array, add_special_tokens=False)
        return token_array.to_numpy(zero_copy_only=False)

    def lexical_featurize(
        self,
        tokenized_documents: Iterable[NDArray[np.uint32]],
    ) -> Tensor:
        return self.lexical_feature_extractor.transform(
            tokenized_documents=tokenized_documents,
        )

    def shard_lexical_features(
        self,
        lexical_features: Tensor,
    ) -> ShardedCsrBatch:
        return self.dense_projector.shard_csr(lexical_features)

    def project_sparse_to_dense(
        self,
        sharded_features: ShardedCsrBatch,
    ) -> Tensor:
        embeddings = self.dense_projector.forward(sharded_features)
        if self.thermal_layout is not None:
            return combine_thermal_bands(embeddings, self.thermal_layout.num_bands)
        return embeddings

    def embed_tokens(
        self,
        tokenized_documents: Iterable[NDArray[np.uint32]],
    ) -> Tensor:
        lexical_features = self.lexical_featurize(tokenized_documents)
        sharded = self.shard_lexical_features(lexical_features)
        sharded = sharded.to(self.dense_projector.device)
        return self.project_sparse_to_dense(sharded)

    def embed_texts(
        self,
        texts: pa.StringArray | Sequence[str],
    ) -> Tensor:
        tokens = self.tokenize(texts)
        embeddings = self.embed_tokens(tokens)
        return embeddings

    @torch.inference_mode()
    def batch_embed_texts(
        self,
        texts: pa.StringArray | Sequence[str],
        batch_size: int = 4096,
        progress_bars: bool = False,
        out: NDArray[np.float32] | None = None,
    ) -> NDArray[np.float32]:
        """Embed a batch of texts with the full Luxical pipeline and return a NumPy array."""
        num_texts = len(texts)
        if out is None:
            out = np.empty(
                (num_texts, self.dense_projector.output_dim), dtype=np.float32
            )
        elif (
            out.shape != (num_texts, self.dense_projector.output_dim)
            or out.dtype != np.float32
        ):
            raise ValueError("Output buffer has the wrong shape or dtype.")

        with (
            tqdm(
                total=num_texts,
                desc="Embedding",
                unit="text",
                unit_scale=True,
                disable=not progress_bars,
            ) as progress,
            tqdm(
                unit="token",
                unit_scale=True,
                position=1,
                disable=not progress_bars,
            ) as token_progress,
        ):
            for start in range(0, num_texts, batch_size):
                end = min(start + batch_size, num_texts)
                batch_texts = texts[start:end]
                batch_tokens = self.tokenize(batch_texts)
                out[start:end] = (
                    self.embed_tokens(batch_tokens).detach().cpu().float().numpy()
                )
                if progress_bars:
                    batch_token_count = sum(len(doc) for doc in batch_tokens)
                    progress.update(end - start)
                    token_progress.update(batch_token_count)
        return out
