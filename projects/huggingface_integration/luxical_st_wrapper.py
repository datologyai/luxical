"""Sentence Transformers integration wrapper for Luxical 2.x models."""

from __future__ import annotations

import inspect
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file as save_safetensors

try:
    from sentence_transformers.sentence_transformer.modules import InputModule
except ImportError:
    from sentence_transformers.models import InputModule

from luxical.checkpoints import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_TOKENIZER_FILENAME,
    model_from_weight_state_dict,
    model_to_tensor_state_dict,
)
from luxical.model import LuxicalEmbeddingModel
from luxical.tokenization import ArrowTokenizer


class Transformer(InputModule):
    """SentenceTransformer InputModule wrapping a native LuxicalEmbeddingModel."""

    config_keys: list[str] = []
    save_in_root: bool = True

    def __init__(self, model: LuxicalEmbeddingModel, **kwargs: Any) -> None:
        super().__init__()
        self.model = model
        self.embedder = model

    def preprocess(
        self,
        inputs: Sequence[str] | str,
        prompt: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        if prompt:
            texts = self._prepend_prompt(texts, prompt)
        return {"inputs": self.model.tokenize(texts)}

    def tokenize(
        self,
        texts: Sequence[str] | str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.preprocess(texts, **kwargs)

    def forward(
        self,
        features: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        tokenized_docs = features["inputs"]
        with torch.inference_mode():
            embeddings = self.model.embed_tokens(tokenized_docs).detach().cpu().float()
        features["sentence_embedding"] = embeddings
        return features

    def get_embedding_dimension(self) -> int:
        return self.model.embedding_dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.get_embedding_dimension()

    @classmethod
    def load(
        cls,
        model_name_or_path: str,
        subfolder: str = "",
        token: bool | str | None = None,
        cache_folder: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        **kwargs: Any,
    ) -> Transformer:
        state_dict = cls.load_torch_weights(
            model_name_or_path,
            subfolder=subfolder,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        tokenizer_path = cls.load_file_path(
            model_name_or_path,
            filename=DEFAULT_TOKENIZER_FILENAME,
            subfolder=subfolder,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if tokenizer_path is None:
            raise FileNotFoundError(
                f"Expected `{DEFAULT_TOKENIZER_FILENAME}` in `{model_name_or_path}`."
            )
        tokenizer = ArrowTokenizer(Path(tokenizer_path).read_text(encoding="utf-8"))
        model = model_from_weight_state_dict(tokenizer, state_dict)
        return cls(model=model, **kwargs)

    def save(
        self,
        output_path: str,
        *args: Any,
        safe_serialization: bool = True,
        **kwargs: Any,
    ) -> None:
        out_dir = Path(output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / DEFAULT_TOKENIZER_FILENAME).write_text(
            self.model.tokenizer.to_str(),
            encoding="utf-8",
        )
        state_dict = model_to_tensor_state_dict(self.model)
        if safe_serialization:
            save_safetensors(
                state_dict, os.path.join(output_path, DEFAULT_CHECKPOINT_FILENAME)
            )
        else:
            torch.save(state_dict, os.path.join(output_path, "pytorch_model.bin"))
        module_src = Path(inspect.getsourcefile(Transformer) or __file__).resolve()
        module_dst = out_dir / "luxical_st_wrapper.py"
        if module_src != module_dst.resolve():
            shutil.copyfile(module_src, module_dst)
