from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pyarrow as pa
import torch
from numpy.typing import NDArray
from torch import Tensor
from tqdm.auto import tqdm

from luxical.lexical_features import (
    LexicalFeatureExtractor,
    flatten_tokenized_documents,
)
from luxical.sequence import SequenceEncoder
from luxical.sparse_to_dense import (
    ShardedCsrBatch,
    SparseToDenseNetwork,
    sharded_csr_batch_from_native,
)
from luxical.thermal import ThermalEmbeddingLayout, combine_thermal_bands
from luxical.tokenization import ArrowTokenizer


TextInput = pa.StringArray | pa.LargeStringArray | pa.ChunkedArray | Sequence[str]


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
        if self.vocab_size != self.dense_projector.input_dim:
            raise ValueError(
                f"Lexical vocabulary size ({self.vocab_size}) must match "
                f"dense_projector input_dim ({self.dense_projector.input_dim})."
            )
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
        return self.lexical_feature_extractor.vocab_size

    @property
    def sequence_encoder(self) -> SequenceEncoder | None:
        return self.dense_projector.sequence_encoder

    @property
    def has_sequence_encoder(self) -> bool:
        return self.sequence_encoder is not None

    def with_sequence_lookup_table(self) -> LuxicalEmbeddingModel:
        """Return a shallow copy in eval mode with ``sequence_encoder.lookup_table`` precomputed.

        Unchanged components (tokenizer, lexical extractor, embedding bag, MLP weights,
        thermal layout) are shared with ``self``.
        """
        return LuxicalEmbeddingModel(
            tokenizer=self.tokenizer,
            lexical_feature_extractor=self.lexical_feature_extractor,
            dense_projector=self.dense_projector.with_sequence_lookup_table(),
            thermal_layout=self.thermal_layout,
        )

    def without_sequence_lookup_table(self) -> LuxicalEmbeddingModel:
        """Return a shallow copy with ``sequence_encoder.lookup_table`` cleared (ready for ``.train()``).

        Unchanged components (tokenizer, lexical extractor, embedding bag, MLP weights,
        thermal layout) are shared with ``self``.
        """
        return LuxicalEmbeddingModel(
            tokenizer=self.tokenizer,
            lexical_feature_extractor=self.lexical_feature_extractor,
            dense_projector=self.dense_projector.without_sequence_lookup_table(),
            thermal_layout=self.thermal_layout,
        )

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

    def with_quantized_embedding_bag(self) -> LuxicalEmbeddingModel:
        """Return a shallow copy with an inference-only asymmetric ``uint8`` embedding bag.

        Unchanged components (tokenizer, lexical extractor, dense MLP weights, thermal layout)
        are shared with ``self``.
        """
        return LuxicalEmbeddingModel(
            tokenizer=self.tokenizer,
            lexical_feature_extractor=self.lexical_feature_extractor,
            dense_projector=self.dense_projector.with_quantized_embedding_bag(),
            thermal_layout=self.thermal_layout,
        )

    def with_dequantized_embedding_bag(
        self, dtype: torch.dtype = torch.float32
    ) -> LuxicalEmbeddingModel:
        """Return a shallow copy with a dequantized floating-point embedding bag.

        Unchanged components (tokenizer, lexical extractor, dense MLP weights, thermal layout)
        are shared with ``self``.
        """
        return LuxicalEmbeddingModel(
            tokenizer=self.tokenizer,
            lexical_feature_extractor=self.lexical_feature_extractor,
            dense_projector=self.dense_projector.with_dequantized_embedding_bag(
                dtype=dtype
            ),
            thermal_layout=self.thermal_layout,
        )

    def _tier_spec_tuples(self) -> list[tuple[int, int]]:
        return [
            (t.vocab_size, t.num_shards) for t in self.dense_projector.embedding_tiers
        ]

    def tokenize(
        self,
        texts: TextInput,
    ) -> Sequence[NDArray[np.uint32]]:
        """Tokenize texts into token-ID arrays.

        PyArrow arrays (``StringArray``, ``LargeStringArray``, ``ChunkedArray``) handle
        null entries cleanly; Python sequences must contain non-null ``str`` values.
        """
        token_array = self.tokenizer.tokenize(texts, add_special_tokens=False)
        return token_array.to_numpy(zero_copy_only=False)

    def lexical_featurize(
        self,
        tokenized_documents: pa.LargeListArray | Iterable[NDArray[np.uint32]],
    ) -> Tensor:
        return self.lexical_feature_extractor.transform(
            tokenized_documents=tokenized_documents,
        )

    def shard_lexical_features(
        self,
        lexical_features: Tensor,
    ) -> ShardedCsrBatch:
        return self.dense_projector.shard_csr(lexical_features)

    def featurize_texts_to_sharded_csr(
        self,
        texts: TextInput,
    ) -> ShardedCsrBatch:
        """Fused Rust tokenization, n-gram TF-IDF, and tier sharding.

        PyArrow arrays handle null entries cleanly; Python sequences must contain
        non-null ``str`` values.
        """
        (
            flat_idx,
            flat_val,
            flat_off,
            tier_nnz_starts,
            tier_offset_starts,
            flat_tokens,
            doc_offsets,
        ) = self.lexical_feature_extractor.native_featurizer.texts_to_sharded_csr(
            self.tokenizer,
            texts,
            self._tier_spec_tuples(),
            add_special_tokens=False,
            return_tokens=self.has_sequence_encoder,
        )
        return sharded_csr_batch_from_native(
            (flat_idx, flat_val, flat_off, tier_nnz_starts, tier_offset_starts),
            self.dense_projector.embedding_tiers,
            batch_size=len(texts),
            vocab_size=self.vocab_size,
            flat_tokens=flat_tokens,
            doc_offsets=doc_offsets,
        )

    def featurize_tokens_to_sharded_csr(
        self,
        tokenized_documents: pa.LargeListArray | Iterable[NDArray[np.uint32]],
    ) -> ShardedCsrBatch:
        """Fused Rust n-gram TF-IDF and tier sharding from pre-tokenized documents."""
        flat_tokens, doc_offsets = flatten_tokenized_documents(tokenized_documents)
        native_out = (
            self.lexical_feature_extractor.native_featurizer.flat_tokens_to_sharded_csr(
                flat_tokens,
                doc_offsets,
                self._tier_spec_tuples(),
            )
        )
        return sharded_csr_batch_from_native(
            native_out,
            self.dense_projector.embedding_tiers,
            batch_size=len(doc_offsets) - 1,
            vocab_size=self.vocab_size,
            flat_tokens=flat_tokens if self.has_sequence_encoder else None,
            doc_offsets=doc_offsets if self.has_sequence_encoder else None,
        )

    def project_sparse_to_dense(
        self,
        sharded_features: ShardedCsrBatch,
    ) -> Tensor:
        embeddings = self.dense_projector.forward(
            sharded_features,
            native_featurizer=self.lexical_feature_extractor.native_featurizer,
        )
        if self.thermal_layout is not None:
            return combine_thermal_bands(embeddings, self.thermal_layout.num_bands)
        return embeddings

    def embed_tokens(
        self,
        tokenized_documents: pa.LargeListArray | Iterable[NDArray[np.uint32]],
    ) -> Tensor:
        sharded = self.featurize_tokens_to_sharded_csr(tokenized_documents)
        sharded = sharded.to(self.dense_projector.device)
        return self.project_sparse_to_dense(sharded)

    def embed_texts(
        self,
        texts: TextInput,
    ) -> Tensor:
        """Embed texts into a dense tensor.

        PyArrow arrays handle null entries cleanly; Python sequences must contain
        non-null ``str`` values.
        """
        sharded = self.featurize_texts_to_sharded_csr(texts)
        sharded = sharded.to(self.dense_projector.device)
        return self.project_sparse_to_dense(sharded)

    @torch.inference_mode()
    def batch_embed_texts(
        self,
        texts: TextInput,
        batch_size: int = 4096,
        progress_bars: bool = False,
        out: NDArray[np.float32] | None = None,
    ) -> NDArray[np.float32]:
        """Embed a batch of texts with the full Luxical pipeline and return a NumPy array.

        PyArrow arrays (``StringArray``, ``LargeStringArray``, ``ChunkedArray``) handle
        null entries cleanly; Python sequences must contain non-null ``str`` values.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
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

        with tqdm(
            total=num_texts,
            desc="Embedding",
            unit="text",
            unit_scale=True,
            disable=not progress_bars,
        ) as progress:
            for start in range(0, num_texts, batch_size):
                end = min(start + batch_size, num_texts)
                batch_texts = texts[start:end]
                out[start:end] = (
                    self.embed_texts(batch_texts).detach().cpu().float().numpy()
                )
                if progress_bars:
                    progress.update(end - start)
        return out
