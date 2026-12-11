"""Hugging Face integration and CLI utilities for Luxical."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pyarrow as pa
import torch
from packaging.version import Version
from torch import Tensor
from transformers import AutoModel, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import ModelOutput

from luxical import __version__ as LUXICAL_VERSION_STR

_LUXICAL_AT_LEAST_V2 = Version(LUXICAL_VERSION_STR).major >= 2

DEFAULT_CHECKPOINT_FILENAME = "model.safetensors"
DEFAULT_TOKENIZER_FILENAME = "tokenizer.json"

_load_native_checkpoint: Callable[..., Any]
model_to_tensor_state_dict: Callable[..., Any]

if _LUXICAL_AT_LEAST_V2:
    from luxical.checkpoints import (
        DEFAULT_CHECKPOINT_FILENAME as _CKPT_DEFAULT_WEIGHTS,
    )
    from luxical.checkpoints import (
        DEFAULT_TOKENIZER_FILENAME as _CKPT_DEFAULT_TOK,
    )
    from luxical.checkpoints import (
        load_model as _load_native_checkpoint,
    )
    from luxical.checkpoints import (
        model_from_weight_state_dict,
        model_to_tensor_state_dict,
    )

    DEFAULT_CHECKPOINT_FILENAME = _CKPT_DEFAULT_WEIGHTS
    DEFAULT_TOKENIZER_FILENAME = _CKPT_DEFAULT_TOK
    model_from_tensor_state_dict = None
else:
    try:
        from luxical.checkpoints import (
            DEFAULT_CHECKPOINT_FILENAME as _CKPT_DEFAULT_WEIGHTS,
        )
        from luxical.checkpoints import (
            DEFAULT_TOKENIZER_FILENAME as _CKPT_DEFAULT_TOK,
        )
        from luxical.checkpoints import (
            load_model as _load_native_checkpoint,
        )
        from luxical.checkpoints import (
            model_from_tensor_state_dict,
            model_to_tensor_state_dict,
        )

        DEFAULT_CHECKPOINT_FILENAME = _CKPT_DEFAULT_WEIGHTS
        DEFAULT_TOKENIZER_FILENAME = _CKPT_DEFAULT_TOK
        model_from_weight_state_dict = None
    except ImportError:
        from luxical.embedder import Embedder  # noqa: E402

        def _load_native_checkpoint(path: str | Path) -> Any:
            return Embedder.load(path)

        def model_to_tensor_state_dict(_model: object) -> Any:
            raise RuntimeError(
                "Hugging Face export of safetensors checkpoints requires "
                "`luxical.checkpoints.model_to_tensor_state_dict` "
                "(luxical 1.x with the checkpoints module, or luxical>=2)."
            )

        model_from_tensor_state_dict = None
        model_from_weight_state_dict = None


def _deserialize_luxical_from_hf_state_dict(
    state_dict: dict[str, Tensor],
    *,
    tokenizer_text: str | None,
) -> Any:
    if _LUXICAL_AT_LEAST_V2:
        if tokenizer_text is None:
            raise ValueError(
                f"Luxical {LUXICAL_VERSION_STR} requires `{DEFAULT_TOKENIZER_FILENAME}` "
                "next to the safetensors weights."
            )
        from luxical.tokenization import ArrowTokenizer

        return model_from_weight_state_dict(
            ArrowTokenizer(tokenizer_text),
            state_dict,
        )
    if model_from_tensor_state_dict is None:
        raise RuntimeError(
            "Cannot load Luxical HF weights: install luxical with the `checkpoints` "
            "module (development 1.x) or upgrade to luxical>=2."
        )
    return model_from_tensor_state_dict(state_dict)


def _native_embedding_dim(model: object) -> int:
    dense = getattr(model, "dense_projector", None)
    if dense is not None:
        return int(dense.output_dim)
    return int(model.embedding_dim)  # type: ignore[attr-defined]


def _native_max_ngram_length(model: object) -> int:
    lf = getattr(model, "lexical_feature_extractor", None)
    if lf is not None:
        return int(lf.vocabulary_ngrams.shape[1])
    return int(model.max_ngram_length)  # type: ignore[attr-defined]


def _native_thermal_temperatures(model: object) -> list[float] | None:
    layout = getattr(model, "thermal_layout", None)
    return None if layout is None else list(layout.temperatures)


def _native_vocab_size(model: object) -> int | None:
    lf = getattr(model, "lexical_feature_extractor", None)
    if lf is not None:
        return int(lf.vocabulary_ngrams.shape[0])
    dense = getattr(model, "dense_projector", None)
    if dense is not None:
        return int(dense.input_dim)
    return None


def _native_embedding_tiers(model: object) -> list[list[int]] | None:
    dense = getattr(model, "dense_projector", None)
    if dense is None:
        return None
    tiers = getattr(dense, "embedding_tiers", None)
    if tiers is None:
        return None
    return [[int(t.vocab_size), int(t.embedding_dim), int(t.num_shards)] for t in tiers]


def _batch_embed_native(
    model: object,
    texts: Sequence[str] | pa.StringArray,
    *,
    batch_size: int,
    progress_bars: bool,
) -> np.ndarray:
    batch = getattr(model, "batch_embed_texts", None)
    if batch is not None:
        return batch(texts, batch_size=batch_size, progress_bars=progress_bars)
    return model(texts, batch_size=batch_size, progress_bars=progress_bars)  # type: ignore[operator]


class LuxicalOneConfig(PretrainedConfig):
    model_type = "luxical-one"

    def __init__(
        self,
        *,
        vocab_size: int | None = None,
        max_ngram_length: int | None = None,
        embedding_dim: int | None = None,
        embedding_tiers: list[list[int]] | None = None,
        thermal_temperatures: list[float] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.max_ngram_length = max_ngram_length
        self.embedding_dim = embedding_dim
        self.embedding_tiers = embedding_tiers
        self.thermal_temperatures = thermal_temperatures


@dataclass
class LuxicalOneModelOutput(ModelOutput):
    embeddings: Tensor


class LuxicalOneModel(PreTrainedModel):
    config_class = LuxicalOneConfig

    @classmethod
    def from_pretrained(  # type: ignore[override]
        cls,
        pretrained_model_name_or_path: str | Path | None,
        *model_args: Any,
        config: LuxicalOneConfig | str | Path | None = None,
        state_dict: dict[str, Tensor] | None = None,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        proxies: dict[str, str] | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        subfolder: str = "",
        **kwargs: Any,
    ) -> LuxicalOneModel:
        from safetensors.torch import load_file as load_safetensors
        from transformers.utils import SAFE_WEIGHTS_NAME, cached_file

        hub_kwargs: dict[str, Any] = {
            "revision": revision,
            "cache_dir": cache_dir,
            "force_download": force_download,
            "proxies": proxies,
            "token": token,
            "local_files_only": local_files_only,
            "subfolder": subfolder,
        }
        non_none_hub_kwargs = {k: v for k, v in hub_kwargs.items() if v is not None}

        if config is None:
            if pretrained_model_name_or_path is None:
                raise ValueError(
                    "Either `pretrained_model_name_or_path` or `config` must be provided."
                )
            config = cls.config_class.from_pretrained(
                pretrained_model_name_or_path,
                **non_none_hub_kwargs,
            )
        elif isinstance(config, (str, Path)):
            config = cls.config_class.from_pretrained(
                config,
                **non_none_hub_kwargs,
            )

        if pretrained_model_name_or_path is not None:
            config.name_or_path = str(pretrained_model_name_or_path)

        def _resolve_file(filename: str) -> Path | None:
            if pretrained_model_name_or_path is None:
                return None
            base = Path(pretrained_model_name_or_path)
            local_candidate = (
                (base / subfolder / filename) if subfolder else (base / filename)
            )
            if local_candidate.is_file():
                return local_candidate
            try:
                resolved = cached_file(
                    pretrained_model_name_or_path,
                    filename,
                    **hub_kwargs,
                )
            except Exception:
                return None
            return Path(resolved) if resolved is not None else None

        weight_path: Path | None = None
        if state_dict is None:
            weight_path = _resolve_file(SAFE_WEIGHTS_NAME)
            if weight_path is None and DEFAULT_CHECKPOINT_FILENAME != SAFE_WEIGHTS_NAME:
                weight_path = _resolve_file(DEFAULT_CHECKPOINT_FILENAME)
            if weight_path is None:
                raise FileNotFoundError(
                    f"Could not resolve `{DEFAULT_CHECKPOINT_FILENAME}` from "
                    f"`{pretrained_model_name_or_path}`."
                )
            state_dict = load_safetensors(str(weight_path))

        tokenizer_path = _resolve_file(DEFAULT_TOKENIZER_FILENAME)
        if tokenizer_path is None and weight_path is not None:
            sibling_tok = weight_path.parent / DEFAULT_TOKENIZER_FILENAME
            if sibling_tok.is_file():
                tokenizer_path = sibling_tok

        tokenizer_text: str | None = None
        if _LUXICAL_AT_LEAST_V2:
            if tokenizer_path is None or not tokenizer_path.is_file():
                raise FileNotFoundError(
                    f"Expected `{DEFAULT_TOKENIZER_FILENAME}` beside {weight_path} "
                    f"or in `{pretrained_model_name_or_path}`."
                )
            tokenizer_text = tokenizer_path.read_text(encoding="utf-8")
        elif tokenizer_path is not None and tokenizer_path.is_file():
            tokenizer_text = tokenizer_path.read_text(encoding="utf-8")

        native_model = _deserialize_luxical_from_hf_state_dict(
            state_dict,
            tokenizer_text=tokenizer_text,
        )
        model = cls(config=config, model=native_model)
        model.eval()
        return model

    def __init__(
        self,
        config: LuxicalOneConfig,
        *,
        model: object | None = None,
    ) -> None:
        self._model = model
        super().__init__(config)
        self.post_init()

    @property
    def device(self) -> torch.device:
        dense = getattr(self._model, "dense_projector", None)
        if isinstance(dense, torch.nn.Module):
            first_param = next(dense.parameters(), None)
            if first_param is not None:
                return first_param.device
        first_param = next(self.parameters(), None)
        return first_param.device if first_param is not None else torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        dense = getattr(self._model, "dense_projector", None)
        if isinstance(dense, torch.nn.Module):
            first_param = next(
                (p for p in dense.parameters() if p.is_floating_point()), None
            )
            if first_param is not None:
                return first_param.dtype
        first_param = next(
            (p for p in self.parameters() if p.is_floating_point()), None
        )
        return first_param.dtype if first_param is not None else torch.float32

    def post_init(self) -> None:
        super().post_init()
        if self._model is not None:
            self.config.vocab_size = _native_vocab_size(self._model)
            self.config.embedding_dim = _native_embedding_dim(self._model)
            self.config.max_ngram_length = _native_max_ngram_length(self._model)
            self.config.embedding_tiers = _native_embedding_tiers(self._model)
            self.config.thermal_temperatures = _native_thermal_temperatures(self._model)

    @property
    def thermal_layout(self) -> Any:
        return getattr(self.to_luxical_model(), "thermal_layout", None)

    def forward(
        self,
        input_texts: Sequence[str] | pa.StringArray | None = None,
        *,
        batch_size: int = 4096,
        progress_bars: bool = False,
    ) -> LuxicalOneModelOutput:
        if input_texts is None:
            raise ValueError("input_texts must be provided")
        embeddings = torch.from_numpy(
            _batch_embed_native(
                self.to_luxical_model(),
                input_texts,
                batch_size=batch_size,
                progress_bars=progress_bars,
            )
        )
        return LuxicalOneModelOutput(embeddings=embeddings)

    def save_pretrained(
        self,
        save_directory: str | Path,
        *args,
        **kwargs,
    ) -> tuple[dict[str, Tensor], LuxicalOneConfig]:
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        self.config.auto_map = {
            "AutoConfig": "luxical_hf_wrapper.LuxicalOneConfig",
            "AutoModel": "luxical_hf_wrapper.LuxicalOneModel",
        }
        luxical_model = self.to_luxical_model()
        if _LUXICAL_AT_LEAST_V2:
            (save_path / DEFAULT_TOKENIZER_FILENAME).write_text(
                luxical_model.tokenizer.to_str(),  # type: ignore[attr-defined]
                encoding="utf-8",
            )
        state_dict = model_to_tensor_state_dict(luxical_model)
        from safetensors.torch import save_file as save_safetensors

        save_safetensors(state_dict, str(save_path / DEFAULT_CHECKPOINT_FILENAME))

        import inspect
        import shutil

        module_src = Path(inspect.getsourcefile(LuxicalOneModel) or __file__).resolve()
        shutil.copyfile(module_src, save_path / "luxical_hf_wrapper.py")
        self.config.save_pretrained(save_path)
        return state_dict, self.config

    def load_state_dict(self, state_dict: dict[str, Tensor], strict: bool = True):  # type: ignore[override]
        if not state_dict and not strict:
            return torch.nn.modules.module._IncompatibleKeys([], [])
        tokenizer_text: str | None = None
        if _LUXICAL_AT_LEAST_V2:
            name_or_path = getattr(self.config, "_name_or_path", None) or getattr(
                self.config, "name_or_path", None
            )
            if not name_or_path:
                if not strict:
                    return torch.nn.modules.module._IncompatibleKeys(
                        [], list(state_dict.keys())
                    )
                raise ValueError(
                    "Luxical checkpoint loading requires `config.name_or_path` to resolve "
                    f"`{DEFAULT_TOKENIZER_FILENAME}`."
                )
            from transformers.utils import cached_file

            try:
                resolved = cached_file(str(name_or_path), DEFAULT_TOKENIZER_FILENAME)
                if resolved is not None:
                    tokenizer_text = Path(resolved).read_text(encoding="utf-8")
            except Exception:
                if not strict:
                    return torch.nn.modules.module._IncompatibleKeys(
                        [], list(state_dict.keys())
                    )
                raise
            if tokenizer_text is None:
                if not strict:
                    return torch.nn.modules.module._IncompatibleKeys(
                        [], list(state_dict.keys())
                    )
                raise FileNotFoundError(
                    f"Could not resolve `{DEFAULT_TOKENIZER_FILENAME}` from `{name_or_path}`."
                )
        else:
            name_or_path = getattr(self.config, "_name_or_path", None) or getattr(
                self.config, "name_or_path", None
            )
            if name_or_path:
                try:
                    from transformers.utils import cached_file

                    resolved = cached_file(
                        str(name_or_path),
                        DEFAULT_TOKENIZER_FILENAME,
                    )
                    tok_path = Path(resolved)
                    if tok_path.is_file():
                        tokenizer_text = tok_path.read_text(encoding="utf-8")
                except Exception:
                    tokenizer_text = None
        try:
            self._model = _deserialize_luxical_from_hf_state_dict(
                state_dict,
                tokenizer_text=tokenizer_text,
            )
            self.config.vocab_size = _native_vocab_size(self._model)
            self.config.embedding_dim = _native_embedding_dim(self._model)
            self.config.max_ngram_length = _native_max_ngram_length(self._model)
            self.config.embedding_tiers = _native_embedding_tiers(self._model)
            self.config.thermal_temperatures = _native_thermal_temperatures(self._model)
            return torch.nn.modules.module._IncompatibleKeys([], [])
        except KeyError as exc:
            if strict:
                raise NotImplementedError(
                    "LuxicalOneModel expected serialized Luxical weight tensors "
                    f"({exc})."
                ) from exc
            return torch.nn.modules.module._IncompatibleKeys(
                [],
                list(state_dict.keys()),
            )

    def get_input_embeddings(self) -> torch.nn.Module:
        raise NotImplementedError("LuxicalOneModel does not expose token embeddings.")

    def set_input_embeddings(self, value: torch.nn.Module) -> None:
        raise NotImplementedError(
            "LuxicalOneModel does not support replacing token embeddings."
        )

    def resize_token_embeddings(self, *args, **kwargs) -> None:
        raise NotImplementedError("LuxicalOneModel does not use token embeddings.")

    def to_luxical_model(self) -> Any:
        if self._model is None:
            raise RuntimeError(
                "Luxical model is not initialized. Load this model via "
                "AutoModel/LuxicalOneModel.from_pretrained so weights can be "
                "decoded into the native Luxical model object."
            )
        return self._model


def export_to_huggingface(
    model: object,
    save_directory: str | Path,
    *,
    config_overrides: dict[str, object] | None = None,
) -> Path:
    save_path = Path(save_directory)
    config = LuxicalOneConfig(
        vocab_size=_native_vocab_size(model),
        max_ngram_length=_native_max_ngram_length(model),
        embedding_dim=_native_embedding_dim(model),
        embedding_tiers=_native_embedding_tiers(model),
        thermal_temperatures=_native_thermal_temperatures(model),
        **(config_overrides or {}),
    )
    config.name_or_path = str(save_path.resolve())
    hf_model = LuxicalOneModel(config=config, model=model)
    hf_model.save_pretrained(save_path)
    return save_path


def load_from_huggingface(model_name_or_path: str | Path) -> Any:
    hf_model = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=True)
    if not isinstance(hf_model, LuxicalOneModel):
        if not hasattr(hf_model, "to_luxical_model"):
            raise TypeError(
                "Expected a Luxical Hugging Face wrapper with `to_luxical_model()`."
            )
        return hf_model.to_luxical_model()
    return hf_model.to_luxical_model()


def _parse_cli_args() -> tuple[str, dict[str, object]]:
    import argparse

    parser = argparse.ArgumentParser(
        description="Luxical Hugging Face export and verification utilities.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser(
        "export",
        help="Export a Hugging Face directory from a Luxical checkpoint",
    )
    p_export.add_argument(
        "--checkpoint",
        type=str,
        help="Path to a Luxical `.npz`, native checkpoint directory, or HF export directory",
    )
    p_export.add_argument(
        "--output-dir",
        type=str,
        help="Directory to write the Hugging Face model",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Verify Hugging Face-loaded model matches native Luxical outputs",
    )
    p_verify.add_argument(
        "--checkpoint",
        type=str,
        help="Path to a Luxical `.npz`, native checkpoint directory, or HF export directory",
    )
    p_verify.add_argument(
        "--export-dir",
        type=str,
        help="HF directory to create/use for verification",
    )

    args = parser.parse_args()
    return args.cmd, vars(args)


def _sample_texts() -> list[str]:
    return [
        "Luxical embeddings make tf-idf sparkle.",
        "This sentence tests the Hugging Face wrapper path.",
        "Short.",
    ]


def _cmd_export(checkpoint: str, output_dir: str) -> None:
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}.")
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    model = _load_native_checkpoint(checkpoint_path)
    export_to_huggingface(model, output_path)
    print(f"Hugging Face directory written to {output_path}")


def _cmd_verify(checkpoint: str, export_dir: str) -> None:
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}.")
    export_path = Path(export_dir).expanduser().resolve()
    export_path.mkdir(parents=True, exist_ok=True)

    texts = _sample_texts()
    model = _load_native_checkpoint(checkpoint_path)
    reference = _batch_embed_native(
        model,
        texts,
        batch_size=4096,
        progress_bars=False,
    )

    export_to_huggingface(model, export_path)
    hf_model = AutoModel.from_pretrained(export_path, trust_remote_code=True)
    hf_model.eval()
    with torch.inference_mode():
        actual = hf_model(texts).embeddings.cpu().numpy()

    np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-6)
    print("Verification succeeded: Hugging Face model matches native Luxical output.")


_public: list[str] = [
    "LuxicalOneConfig",
    "LuxicalOneModel",
    "DEFAULT_CHECKPOINT_FILENAME",
    "DEFAULT_TOKENIZER_FILENAME",
    "export_to_huggingface",
    "load_from_huggingface",
    "load_model",
    "model_to_tensor_state_dict",
]
if _LUXICAL_AT_LEAST_V2:
    _public.append("model_from_weight_state_dict")
else:
    if model_from_tensor_state_dict is not None:
        _public.append("model_from_tensor_state_dict")

__all__ = _public

load_model = _load_native_checkpoint

if __name__ == "__main__":
    command, values = _parse_cli_args()
    if command == "export":
        _cmd_export(
            checkpoint=str(values["checkpoint"]), output_dir=str(values["output_dir"])
        )
    elif command == "verify":
        _cmd_verify(
            checkpoint=str(values["checkpoint"]), export_dir=str(values["export_dir"])
        )
    else:
        raise SystemExit(f"Unknown command: {command}")
