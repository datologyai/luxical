from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import fsspec
import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save as save_safetensors_bytes

from luxical.lexical_features import LexicalFeatureExtractor
from luxical.misc_utils import open_binary_path, open_text_path
from luxical.model import LuxicalEmbeddingModel
from luxical.quantization import dequantize_rows_asymmetric_u8
from luxical.sequence import SequenceEncoder, SequenceEncoderConfig
from luxical.sparse_to_dense import (
    EmbeddingTierSpec,
    QuantizedSparseTieredEmbeddingBag,
    SparseToDenseNetwork,
)
from luxical.thermal import ThermalEmbeddingLayout
from luxical.tokenization import ArrowTokenizer

# Checkpoint format versions:
#   1: Legacy format (Luxical 1.x .npz and early safetensors: single-shard bag + post-embedding ReLU)
#   4: Luxical 2.0 canonical safetensors (frequency-tiered modulo-sharded bags + mlp_layer_* + optional thermal)
#   5: Luxical 3.0+ safetensors (omits redundant ngram_keys/ngram_vals; optional uint8 tiers + optional sequence encoder)
CURRENT_MODEL_FORMAT_VERSION = 5
SUPPORTED_MODEL_FORMAT_VERSIONS = (1, 4, CURRENT_MODEL_FORMAT_VERSION)
DEFAULT_CHECKPOINT_FILENAME = "model.safetensors"
DEFAULT_TOKENIZER_FILENAME = "tokenizer.json"
STATE_KEY_PREFIX = "embedder"
THERMAL_TEMPERATURES_KEY = "thermal_temperatures"
EMBEDDING_TIER_SPECS_KEY = "embedding_tier_specs"
EMBEDDING_TIER_WEIGHT_PREFIX = "embedding_tier_weight"
EMBEDDING_TIER_SCALE_PREFIX = "embedding_tier_scale"
EMBEDDING_TIER_BIAS_PREFIX = "embedding_tier_bias"
NUM_MLP_LAYERS_KEY = "num_mlp_layers"
MLP_LAYER_PREFIX = "mlp_layer"
SEQ_CONFIG_KEY = "seq_config"
SEQ_TIER_PROJ_PREFIX = "seq_tier_proj"


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Detached CPU checkpoint state safe to serialize and write on a background thread."""

    tokenizer_json: str
    tensor_state: OrderedDict[str, torch.Tensor]


def _is_remote_uri(path_str: str) -> bool:
    return "://" in path_str


def _normalize_uri(path: str | Path) -> str:
    raw = str(path)
    if _is_remote_uri(raw):
        return raw.rstrip("/")
    return str(Path(raw).expanduser().resolve())


def _join_uri(dir_uri: str, filename: str) -> str:
    return f"{dir_uri.rstrip('/')}/{filename}"


def _path_exists(uri: str, *, require_file: bool = False) -> bool:
    if _is_remote_uri(uri):
        fs, path = fsspec.url_to_fs(uri)
        return bool(fs.exists(path))
    p = Path(uri)
    return p.is_file() if require_file else p.exists()


def _cpu_tensor(state_dict: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    tensor = state_dict[f"{STATE_KEY_PREFIX}.{name}"]
    if tensor.device.type != "cpu":
        raise ValueError(
            f"Checkpoint tensor '{STATE_KEY_PREFIX}.{name}' must reside on CPU, got {tensor.device}."
        )
    return tensor


def _layer_tensor(
    state_dict: Mapping[str, torch.Tensor],
    name: str,
    expected_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    tensor = _cpu_tensor(state_dict, name)
    if tensor.dtype != expected_dtype:
        raise ValueError(
            f"Checkpoint layer '{STATE_KEY_PREFIX}.{name}' must have dtype {expected_dtype}, got {tensor.dtype}."
        )
    return tensor


def _build_legacy_v1_model(
    tokenizer: ArrowTokenizer,
    vocabulary_ngrams: NDArray[np.uint32],
    ngram_keys: NDArray[np.int64],
    ngram_values: NDArray[np.uint32],
    idf_values: NDArray[np.float32],
    layers: Sequence[torch.Tensor | NDArray[np.float32]],
    *,
    embedding_bag_dtype: torch.dtype | None = None,
) -> LuxicalEmbeddingModel:
    tier_spec = EmbeddingTierSpec(
        vocab_size=int(layers[0].shape[1]),
        embedding_dim=int(layers[0].shape[0]),
        num_shards=1,
    )
    dense = SparseToDenseNetwork(
        embedding_tiers=(tier_spec,),
        tier_layers=[layers[0]],
        dense_layers=list(layers[1:]),
        _legacy_embedding_relu=True,
        embedding_bag_dtype=embedding_bag_dtype,
    )
    dense.eval()
    return LuxicalEmbeddingModel(
        tokenizer=tokenizer,
        lexical_feature_extractor=LexicalFeatureExtractor(
            vocabulary_ngrams=vocabulary_ngrams,
            ngram_keys=ngram_keys,
            ngram_values=ngram_values,
            idf_values=idf_values,
        ),
        dense_projector=dense,
    )


def _cpu_copy(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor.detach().to(device="cpu", dtype=dtype).contiguous().clone()


def model_to_tensor_state_dict(
    model: LuxicalEmbeddingModel,
) -> OrderedDict[str, torch.Tensor]:
    state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()

    def put(name: str, tensor: torch.Tensor) -> None:
        state_dict[f"{STATE_KEY_PREFIX}.{name}"] = tensor

    extractor = model.lexical_feature_extractor
    projector = model.dense_projector
    embedding_bag = projector.embedding_bag

    # Luxical 2.0+ does not target v1 for new models, but v1 serialization is retained so
    # loaded 1.x models (which require the post-embedding ReLU absent from v4/v5) can still
    # be fine-tuned, re-saved, or exported to Hugging Face safetensors without losing parity.
    if projector._legacy_embedding_relu:
        if model.thermal_layout is not None:
            raise ValueError("Legacy v1 checkpoints do not support thermal_layout.")
        if embedding_bag.is_quantized:
            raise ValueError("Legacy v1 checkpoints do not support quantized weights.")
        put("version", torch.tensor([1], dtype=torch.int64))
        put("recognized_ngrams", torch.from_numpy(extractor.vocabulary_ngrams))
        put("ngram_keys", torch.from_numpy(extractor.ngram_keys))
        put("ngram_vals", torch.from_numpy(extractor.ngram_values))
        put("idf_values", torch.from_numpy(extractor.idf_values))
        all_layers = _dense_layers_as_numpy(projector)
        put("num_layers", torch.tensor([len(all_layers)], dtype=torch.int64))
        for index, layer in enumerate(all_layers):
            put(f"nn_layer_{index}", torch.from_numpy(layer))
        return state_dict

    # v5 omits redundant ngram_keys/ngram_vals (~34 MiB at 3M vocab); recomputed in Rust on load.
    put("version", torch.tensor([CURRENT_MODEL_FORMAT_VERSION], dtype=torch.int64))
    put("recognized_ngrams", torch.from_numpy(extractor.vocabulary_ngrams))
    put("idf_values", torch.from_numpy(extractor.idf_values))

    tier_rows = [
        [s.vocab_size, s.embedding_dim, s.num_shards] for s in projector.embedding_tiers
    ]
    put(EMBEDDING_TIER_SPECS_KEY, torch.tensor(tier_rows, dtype=torch.int64))
    if isinstance(embedding_bag, QuantizedSparseTieredEmbeddingBag):
        for t, tier in enumerate(embedding_bag.tiers):
            put(
                f"{EMBEDDING_TIER_WEIGHT_PREFIX}_{t}",
                _cpu_copy(tier.qweight.T, torch.uint8),
            )
            put(
                f"{EMBEDDING_TIER_SCALE_PREFIX}_{t}",
                _cpu_copy(tier.scales, torch.float32),
            )
            put(
                f"{EMBEDDING_TIER_BIAS_PREFIX}_{t}",
                _cpu_copy(tier.biases, torch.float32),
            )
    else:
        for t, layer in enumerate(embedding_bag.tier_layers_logical()):
            put(f"{EMBEDDING_TIER_WEIGHT_PREFIX}_{t}", _cpu_copy(layer, torch.float32))

    mlp_layers = list(projector.dense_layers)
    put(NUM_MLP_LAYERS_KEY, torch.tensor([len(mlp_layers)], dtype=torch.int64))
    for index, layer in enumerate(mlp_layers):
        put(f"{MLP_LAYER_PREFIX}_{index}", _cpu_copy(layer, torch.float32))

    if projector.sequence_encoder is not None:
        _put_sequence_encoder_state(put, projector.sequence_encoder)

    if model.thermal_layout is not None:
        temps = torch.tensor(model.thermal_layout.temperatures, dtype=torch.float64)
        put(THERMAL_TEMPERATURES_KEY, temps)
    return state_dict


def _put_sequence_encoder_state(
    put: Callable[[str, torch.Tensor], None],
    sequence_encoder: SequenceEncoder,
) -> None:
    te = sequence_encoder.tied_embedder
    cfg = sequence_encoder.config
    put(
        SEQ_CONFIG_KEY,
        torch.tensor(
            [
                cfg.token_dim,
                cfg.state_dim,
                te.max_ngram_order,
                0 if cfg.max_tokens is None else cfg.max_tokens,
                cfg.max_vocab_size,
                sequence_encoder.vocab_size,
            ],
            dtype=torch.int64,
        ),
    )
    for t, proj in enumerate(te.tier_projs):
        assert isinstance(proj, torch.nn.Linear)
        put(f"{SEQ_TIER_PROJ_PREFIX}_{t}", _cpu_copy(proj.weight, torch.float32))
    put("seq_order_weights", _cpu_copy(te.order_weights, torch.float32))
    put("seq_oov_emb", _cpu_copy(te.oov_emb, torch.float32))
    put("seq_emb_norm_weight", _cpu_copy(te.emb_norm.weight, torch.float32))
    put("seq_emb_norm_bias", _cpu_copy(te.emb_norm.bias, torch.float32))
    put(
        "seq_proj_fwd_weight",
        _cpu_copy(sequence_encoder.proj_fwd.weight, torch.float32),
    )
    put("seq_proj_fwd_bias", _cpu_copy(sequence_encoder.proj_fwd.bias, torch.float32))
    put(
        "seq_proj_bwd_weight",
        _cpu_copy(sequence_encoder.proj_bwd.weight, torch.float32),
    )
    put("seq_proj_bwd_bias", _cpu_copy(sequence_encoder.proj_bwd.bias, torch.float32))
    put(
        "seq_write_gate_fwd_weight",
        _cpu_copy(sequence_encoder.write_gate_fwd.weight, torch.float32),
    )
    put(
        "seq_write_gate_fwd_bias",
        _cpu_copy(sequence_encoder.write_gate_fwd.bias, torch.float32),
    )
    put(
        "seq_write_gate_bwd_weight",
        _cpu_copy(sequence_encoder.write_gate_bwd.weight, torch.float32),
    )
    put(
        "seq_write_gate_bwd_bias",
        _cpu_copy(sequence_encoder.write_gate_bwd.bias, torch.float32),
    )
    put(
        "seq_q_doc_proj_weight",
        _cpu_copy(sequence_encoder.q_doc_proj.weight, torch.float32),
    )
    put("seq_norm_weight", _cpu_copy(sequence_encoder.seq_norm.weight, torch.float32))
    put("seq_norm_bias", _cpu_copy(sequence_encoder.seq_norm.bias, torch.float32))
    put("seq_scale", _cpu_copy(sequence_encoder.seq_scale, torch.float32))


def _load_sequence_encoder_state(
    state_dict: Mapping[str, torch.Tensor],
    *,
    vocabulary_ngrams: NDArray[np.uint32],
    idf_values: NDArray[np.float32],
    tier_specs: Sequence[EmbeddingTierSpec],
) -> SequenceEncoder:
    cfg_tensor = _cpu_tensor(state_dict, SEQ_CONFIG_KEY)
    if cfg_tensor.ndim != 1 or cfg_tensor.numel() != 6:
        raise ValueError(
            f"Checkpoint {SEQ_CONFIG_KEY} must be a 1D tensor of length 6, got {tuple(cfg_tensor.shape)}."
        )
    (
        token_dim,
        state_dim,
        max_ngram_order,
        max_tokens_raw,
        max_vocab_size,
        vocab_size_uni,
    ) = (int(x) for x in cfg_tensor.tolist())
    encoder_config = SequenceEncoderConfig(
        token_dim=token_dim,
        state_dim=state_dim,
        max_ngram_order=max_ngram_order,
        max_tokens=None if max_tokens_raw == 0 else max_tokens_raw,
        max_vocab_size=max_vocab_size,
    )
    encoder = SequenceEncoder(
        config=encoder_config,
        vocab_size=vocab_size_uni,
        vocabulary_ngrams=vocabulary_ngrams,
        idf_values=idf_values,
        tier_specs=tier_specs,
    )
    te = encoder.tied_embedder
    with torch.no_grad():
        for t, proj in enumerate(te.tier_projs):
            assert isinstance(proj, torch.nn.Linear)
            proj.weight.copy_(_layer_tensor(state_dict, f"{SEQ_TIER_PROJ_PREFIX}_{t}"))
        te.order_weights.copy_(_layer_tensor(state_dict, "seq_order_weights"))
        te.oov_emb.copy_(_layer_tensor(state_dict, "seq_oov_emb"))
        te.emb_norm.weight.copy_(_layer_tensor(state_dict, "seq_emb_norm_weight"))
        te.emb_norm.bias.copy_(_layer_tensor(state_dict, "seq_emb_norm_bias"))
        encoder.proj_fwd.weight.copy_(_layer_tensor(state_dict, "seq_proj_fwd_weight"))
        encoder.proj_fwd.bias.copy_(_layer_tensor(state_dict, "seq_proj_fwd_bias"))
        encoder.proj_bwd.weight.copy_(_layer_tensor(state_dict, "seq_proj_bwd_weight"))
        encoder.proj_bwd.bias.copy_(_layer_tensor(state_dict, "seq_proj_bwd_bias"))
        encoder.write_gate_fwd.weight.copy_(
            _layer_tensor(state_dict, "seq_write_gate_fwd_weight")
        )
        encoder.write_gate_fwd.bias.copy_(
            _layer_tensor(state_dict, "seq_write_gate_fwd_bias")
        )
        encoder.write_gate_bwd.weight.copy_(
            _layer_tensor(state_dict, "seq_write_gate_bwd_weight")
        )
        encoder.write_gate_bwd.bias.copy_(
            _layer_tensor(state_dict, "seq_write_gate_bwd_bias")
        )
        encoder.q_doc_proj.weight.copy_(
            _layer_tensor(state_dict, "seq_q_doc_proj_weight")
        )
        encoder.seq_norm.weight.copy_(_layer_tensor(state_dict, "seq_norm_weight"))
        encoder.seq_norm.bias.copy_(_layer_tensor(state_dict, "seq_norm_bias"))
        encoder.seq_scale.copy_(_layer_tensor(state_dict, "seq_scale"))
    return encoder


def model_from_weight_state_dict(
    tokenizer: ArrowTokenizer,
    state_dict: Mapping[str, torch.Tensor],
    *,
    embedding_bag_dtype: torch.dtype | None = None,
    build_sequence_lookup_table: bool = True,
) -> LuxicalEmbeddingModel:
    version = int(_cpu_tensor(state_dict, "version")[0].item())
    if version not in SUPPORTED_MODEL_FORMAT_VERSIONS:
        supported = ", ".join(str(v) for v in SUPPORTED_MODEL_FORMAT_VERSIONS)
        raise NotImplementedError(
            f"Unsupported model version {version}. This code supports versions {supported}."
        )

    vocabulary_ngrams = _cpu_tensor(state_dict, "recognized_ngrams").numpy().copy()
    idf_tensor = _cpu_tensor(state_dict, "idf_values")
    if idf_tensor.dtype != torch.float32:
        raise ValueError(
            f"Checkpoint idf_values must have dtype float32, got {idf_tensor.dtype}."
        )
    idf_values = idf_tensor.numpy().copy()

    has_saved_ngram_map = (
        f"{STATE_KEY_PREFIX}.ngram_keys" in state_dict
        and f"{STATE_KEY_PREFIX}.ngram_vals" in state_dict
    )

    if version == 1:
        ngram_keys = _cpu_tensor(state_dict, "ngram_keys").numpy().copy()
        ngram_values = _cpu_tensor(state_dict, "ngram_vals").numpy().copy()
        num_layers = int(_cpu_tensor(state_dict, "num_layers")[0].item())
        layers = [_layer_tensor(state_dict, f"nn_layer_{i}") for i in range(num_layers)]
        return _build_legacy_v1_model(
            tokenizer,
            vocabulary_ngrams,
            ngram_keys,
            ngram_values,
            idf_values,
            layers,
            embedding_bag_dtype=embedding_bag_dtype,
        )

    if has_saved_ngram_map:
        lexical_extractor = LexicalFeatureExtractor(
            vocabulary_ngrams=vocabulary_ngrams,
            ngram_keys=_cpu_tensor(state_dict, "ngram_keys").numpy().copy(),
            ngram_values=_cpu_tensor(state_dict, "ngram_vals").numpy().copy(),
            idf_values=idf_values,
        )
    else:
        lexical_extractor = LexicalFeatureExtractor.from_vocabulary_ngrams(
            vocabulary_ngrams, idf_values
        )

    specs_tensor = _cpu_tensor(state_dict, EMBEDDING_TIER_SPECS_KEY)
    if specs_tensor.ndim != 2 or specs_tensor.shape[1] != 3:
        raise ValueError(
            f"Checkpoint {EMBEDDING_TIER_SPECS_KEY} must have shape (T, 3)."
        )
    tier_specs = tuple(
        EmbeddingTierSpec(int(row[0]), int(row[1]), int(row[2]))
        for row in specs_tensor.tolist()
    )
    has_quantized_tiers = (
        version == CURRENT_MODEL_FORMAT_VERSION
        and f"{STATE_KEY_PREFIX}.{EMBEDDING_TIER_SCALE_PREFIX}_0" in state_dict
    )
    tier_scales: list[torch.Tensor] | None = None
    tier_biases: list[torch.Tensor] | None = None
    effective_bag_dtype = embedding_bag_dtype
    if has_quantized_tiers:
        q_tiers = [
            _layer_tensor(
                state_dict, f"{EMBEDDING_TIER_WEIGHT_PREFIX}_{t}", torch.uint8
            )
            for t in range(len(tier_specs))
        ]
        loaded_scales = [
            _layer_tensor(state_dict, f"{EMBEDDING_TIER_SCALE_PREFIX}_{t}")
            for t in range(len(tier_specs))
        ]
        loaded_biases = [
            _layer_tensor(state_dict, f"{EMBEDDING_TIER_BIAS_PREFIX}_{t}")
            for t in range(len(tier_specs))
        ]
        if embedding_bag_dtype is None or embedding_bag_dtype == torch.uint8:
            tier_layers = q_tiers
            tier_scales = loaded_scales
            tier_biases = loaded_biases
            effective_bag_dtype = None
        else:
            tier_layers = [
                dequantize_rows_asymmetric_u8(q.T, s, b).T.contiguous()
                for q, s, b in zip(q_tiers, loaded_scales, loaded_biases, strict=True)
            ]
    else:
        tier_layers = [
            _layer_tensor(state_dict, f"{EMBEDDING_TIER_WEIGHT_PREFIX}_{t}")
            for t in range(len(tier_specs))
        ]

    num_mlp_layers = int(_cpu_tensor(state_dict, NUM_MLP_LAYERS_KEY)[0].item())
    mlp_layers = [
        _layer_tensor(state_dict, f"{MLP_LAYER_PREFIX}_{i}")
        for i in range(num_mlp_layers)
    ]
    sequence_encoder: SequenceEncoder | None = None
    if f"{STATE_KEY_PREFIX}.{SEQ_CONFIG_KEY}" in state_dict:
        if version != CURRENT_MODEL_FORMAT_VERSION:
            raise ValueError(
                f"Sequence encoder checkpoints require format version {CURRENT_MODEL_FORMAT_VERSION}, got {version}."
            )
        sequence_encoder = _load_sequence_encoder_state(
            state_dict,
            vocabulary_ngrams=vocabulary_ngrams,
            idf_values=idf_values,
            tier_specs=tier_specs,
        )
    dense = SparseToDenseNetwork(
        embedding_tiers=tier_specs,
        tier_layers=tier_layers,
        dense_layers=mlp_layers,
        embedding_bag_dtype=effective_bag_dtype,
        tier_scales=tier_scales,
        tier_biases=tier_biases,
        sequence_encoder=sequence_encoder,
    )
    dense.eval()
    if build_sequence_lookup_table and sequence_encoder is not None:
        sequence_encoder.lookup_table = sequence_encoder.compute_inference_lookup_table(
            dense.embedding_bag
        )

    thermal_layout = None
    if f"{STATE_KEY_PREFIX}.{THERMAL_TEMPERATURES_KEY}" in state_dict:
        temperatures = _cpu_tensor(state_dict, THERMAL_TEMPERATURES_KEY)
        if temperatures.ndim != 1:
            raise ValueError("Thermal checkpoint temperatures must be one-dimensional.")
        thermal_layout = ThermalEmbeddingLayout(
            tuple(temperatures.tolist()), dense.output_dim
        )

    return LuxicalEmbeddingModel(
        tokenizer=tokenizer,
        lexical_feature_extractor=lexical_extractor,
        dense_projector=dense,
        thermal_layout=thermal_layout,
    )


def snapshot_model(model: LuxicalEmbeddingModel) -> CheckpointSnapshot:
    """Capture a detached CPU snapshot of ``model`` for non-blocking checkpoint writing."""
    return CheckpointSnapshot(
        model.tokenizer.to_str(), model_to_tensor_state_dict(model)
    )


def save_checkpoint_snapshot(snapshot: CheckpointSnapshot, path: str | Path) -> str:
    """Write ``tokenizer.json`` and ``model.safetensors`` from a :class:`CheckpointSnapshot`."""
    dir_uri = resolve_checkpoint_save_directory(path)
    if _is_remote_uri(dir_uri):
        fs, root = fsspec.url_to_fs(dir_uri)
        fs.makedirs(root, exist_ok=True)
    else:
        Path(dir_uri).mkdir(parents=True, exist_ok=True)
    tokenizer_uri = _join_uri(dir_uri, DEFAULT_TOKENIZER_FILENAME)
    weights_uri = _join_uri(dir_uri, DEFAULT_CHECKPOINT_FILENAME)
    with open_text_path(tokenizer_uri, "w") as f:
        f.write(snapshot.tokenizer_json)
    with open_binary_path(weights_uri, "wb") as f:
        f.write(save_safetensors_bytes(snapshot.tensor_state))
    return weights_uri


def save_model(model: LuxicalEmbeddingModel, path: str | Path) -> str:
    """Write `tokenizer.json` and `model.safetensors` inside the given directory (local or fsspec URI)."""
    return save_checkpoint_snapshot(snapshot_model(model), path)


def load_model(
    path: str | Path,
    *,
    embedding_bag_dtype: torch.dtype | None = None,
    build_sequence_lookup_table: bool = True,
) -> LuxicalEmbeddingModel:
    """Load a :class:`LuxicalEmbeddingModel` in CPU eval mode from a local directory or fsspec URI.

    Args:
        path: Checkpoint directory (or legacy ``.npz`` file) path or fsspec URI.
        embedding_bag_dtype: Optional dtype override for the Layer-0 embedding bag
            (e.g. ``torch.float16`` to halve CPU RAM or ``torch.float32`` to dequantize a
            ``uint8`` checkpoint).
        build_sequence_lookup_table: For hybrid models with a :class:`SequenceEncoder`,
            precompute the ``uint8`` CPU inference lookup table during load (default ``True``).
            Pass ``False`` when loading for fine-tuning or GPU execution to skip building
            the CPU table.
    """
    loc = _normalize_uri(path)
    if is_legacy_npz_path(loc):
        return load_model_from_legacy_npz(loc, embedding_bag_dtype=embedding_bag_dtype)
    weights_uri, tokenizer_uri = resolve_safetensors_checkpoint_paths(loc)
    with open_text_path(tokenizer_uri, "r") as f:
        tokenizer = ArrowTokenizer(f.read())
    if _is_remote_uri(weights_uri):
        with open_binary_path(weights_uri, "rb") as f:
            state_dict = load_safetensors_bytes(f.read())
    else:
        state_dict = load_safetensors_file(weights_uri, device="cpu")
    return model_from_weight_state_dict(
        tokenizer,
        state_dict,
        embedding_bag_dtype=embedding_bag_dtype,
        build_sequence_lookup_table=build_sequence_lookup_table,
    )


def load_model_from_legacy_npz(
    path: str | Path,
    *,
    embedding_bag_dtype: torch.dtype | None = None,
) -> LuxicalEmbeddingModel:
    loc = _normalize_uri(path)
    with open_binary_path(loc, "rb") as f, np.load(f, allow_pickle=False) as npzfile:
        version = int(npzfile["version"].item())
        if version != 1:
            raise NotImplementedError(
                f"Unsupported model version {version}. Legacy npz supports version 1."
            )

        tokenizer = ArrowTokenizer(npzfile["tokenizer"].tobytes().decode("utf-8"))
        vocabulary_ngrams = npzfile["recognized_ngrams"]
        ngram_keys = npzfile["ngram_hash_to_ngram_idx_keys"]
        ngram_values = npzfile["ngram_hash_to_ngram_idx_values"]
        idf_values = npzfile["idf_values"]
        num_layers = int(npzfile["num_nn_layers"][0])
        layers = [npzfile[f"nn_layer_{index}"] for index in range(num_layers)]

    return _build_legacy_v1_model(
        tokenizer,
        vocabulary_ngrams,
        ngram_keys,
        ngram_values,
        idf_values,
        layers,
        embedding_bag_dtype=embedding_bag_dtype,
    )


def resolve_safetensors_checkpoint_paths(
    checkpoint_dir: str | Path,
) -> tuple[str, str]:
    """Return URIs/paths to ``model.safetensors`` and ``tokenizer.json`` under ``checkpoint_dir``."""
    dir_uri = _normalize_uri(checkpoint_dir)
    if not _path_exists(dir_uri):
        raise FileNotFoundError(f"Checkpoint directory does not exist: {dir_uri}")
    if not _is_remote_uri(dir_uri) and not Path(dir_uri).is_dir():
        raise ValueError(
            "Safetensors checkpoints are loaded from a directory; "
            f"not a directory: {dir_uri}"
        )
    weights_uri = _join_uri(dir_uri, DEFAULT_CHECKPOINT_FILENAME)
    tokenizer_uri = _join_uri(dir_uri, DEFAULT_TOKENIZER_FILENAME)
    if not _path_exists(weights_uri, require_file=True):
        raise FileNotFoundError(
            f"Missing `{DEFAULT_CHECKPOINT_FILENAME}` in checkpoint directory {dir_uri}."
        )
    if not _path_exists(tokenizer_uri, require_file=True):
        raise FileNotFoundError(
            f"Missing `{DEFAULT_TOKENIZER_FILENAME}` in checkpoint directory {dir_uri}."
        )
    return weights_uri, tokenizer_uri


def resolve_checkpoint_save_directory(path: str | Path) -> str:
    dir_uri = _normalize_uri(path)
    seg = dir_uri.rsplit("/", 1)[-1]
    if seg.endswith(".npz"):
        raise ValueError(
            "Luxical writes safetensors checkpoints. Legacy `.npz` is load-only."
        )
    if seg.endswith(".safetensors"):
        raise ValueError(
            "Pass a checkpoint directory; weights are saved as "
            f"`{DEFAULT_CHECKPOINT_FILENAME}` inside it."
        )
    if not _is_remote_uri(dir_uri):
        p = Path(dir_uri)
        if p.exists() and not p.is_dir():
            raise ValueError(f"Checkpoint path must be a directory: {p}")
    return dir_uri


def is_legacy_npz_path(path: str | Path) -> bool:
    return str(path).endswith(".npz")


def _dense_layers_as_numpy(network: SparseToDenseNetwork) -> list[NDArray[np.float32]]:
    logical_layers = [
        *network.embedding_bag.tier_layers_logical(),
        *list(network.dense_layers),
    ]
    return [
        layer.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        .clone()
        .numpy()
        for layer in logical_layers
    ]
