from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import fsspec
import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save as save_safetensors_bytes

from luxical.lexical_features import LexicalFeatureExtractor
from luxical.misc_utils import open_binary_path, open_text_path
from luxical.model import LuxicalEmbeddingModel
from luxical.sparse_to_dense import EmbeddingTierSpec, SparseToDenseNetwork
from luxical.thermal import ThermalEmbeddingLayout
from luxical.tokenization import ArrowTokenizer

# Checkpoint format versions:
#   v1: Legacy format (Luxical 1.x .npz and early safetensors: single-shard bag + post-embedding ReLU)
#   v4: Luxical 2.0 canonical safetensors (frequency-tiered modulo-sharded bags + mlp_layer_* + optional thermal)
LEGACY_MODEL_FORMAT_VERSION = 1
LUXICAL_TWO_MODEL_FORMAT_VERSION = 4
SUPPORTED_MODEL_FORMAT_VERSIONS = (
    LEGACY_MODEL_FORMAT_VERSION,
    LUXICAL_TWO_MODEL_FORMAT_VERSION,
)
DEFAULT_CHECKPOINT_FILENAME = "model.safetensors"
DEFAULT_TOKENIZER_FILENAME = "tokenizer.json"
STATE_KEY_PREFIX = "embedder"
THERMAL_TEMPERATURES_KEY = "thermal_temperatures"
EMBEDDING_TIER_SPECS_KEY = "embedding_tier_specs"
EMBEDDING_TIER_WEIGHT_PREFIX = "embedding_tier_weight"
NUM_MLP_LAYERS_KEY = "num_mlp_layers"
MLP_LAYER_PREFIX = "mlp_layer"

T_IntDictKey = TypeVar("T_IntDictKey", np.int32, np.int64)
T_IntDictValue = TypeVar("T_IntDictValue", np.int32, np.int64, np.uint32)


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


def _f32_layer_tensor(
    state_dict: Mapping[str, torch.Tensor], name: str
) -> torch.Tensor:
    tensor = _cpu_tensor(state_dict, name)
    if tensor.dtype != torch.float32:
        raise ValueError(
            f"Checkpoint layer '{STATE_KEY_PREFIX}.{name}' must have dtype float32, got {tensor.dtype}."
        )
    return tensor.clone()


def _build_legacy_v1_model(
    tokenizer: ArrowTokenizer,
    vocabulary_ngrams: NDArray[np.uint32],
    ngram_keys: NDArray[np.int64],
    ngram_values: NDArray[np.uint32],
    idf_values: NDArray[np.float32],
    layers: Sequence[torch.Tensor | NDArray[np.float32]],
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
    )
    return LuxicalEmbeddingModel(
        tokenizer=tokenizer,
        lexical_feature_extractor=LexicalFeatureExtractor(
            vocabulary_ngrams=np.ascontiguousarray(vocabulary_ngrams, dtype=np.uint32),
            ngram_keys=np.ascontiguousarray(ngram_keys, dtype=np.int64),
            ngram_values=np.ascontiguousarray(ngram_values, dtype=np.uint32),
            idf_values=np.ascontiguousarray(idf_values, dtype=np.float32),
        ),
        dense_projector=dense,
    )


def model_to_tensor_state_dict(
    model: LuxicalEmbeddingModel,
) -> OrderedDict[str, torch.Tensor]:
    state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()

    def put(name: str, tensor: torch.Tensor) -> None:
        state_dict[f"{STATE_KEY_PREFIX}.{name}"] = tensor

    extractor = model.lexical_feature_extractor
    ngram_keys, ngram_values = extractor.unpacked_ngram_map
    projector = model.dense_projector
    all_layers = _dense_layers_as_numpy(projector)

    if projector.has_legacy_embedding_relu:
        if model.thermal_layout is not None:
            raise ValueError("Legacy v1 checkpoints do not support thermal_layout.")
        put("version", torch.tensor([LEGACY_MODEL_FORMAT_VERSION], dtype=torch.int64))
    else:
        put(
            "version",
            torch.tensor([LUXICAL_TWO_MODEL_FORMAT_VERSION], dtype=torch.int64),
        )

    put("recognized_ngrams", torch.from_numpy(extractor.vocabulary_ngrams))
    put("ngram_keys", torch.from_numpy(ngram_keys))
    put("ngram_vals", torch.from_numpy(ngram_values))
    put("idf_values", torch.from_numpy(extractor.idf_values))

    if projector.has_legacy_embedding_relu:
        put("num_layers", torch.tensor([len(all_layers)], dtype=torch.int64))
        for index, layer in enumerate(all_layers):
            put(f"nn_layer_{index}", torch.from_numpy(layer))
        return state_dict

    num_tiers = len(projector.embedding_tiers)
    tier_rows = [
        [s.vocab_size, s.embedding_dim, s.num_shards] for s in projector.embedding_tiers
    ]
    put(EMBEDDING_TIER_SPECS_KEY, torch.tensor(tier_rows, dtype=torch.int64))
    for t, layer in enumerate(all_layers[:num_tiers]):
        put(f"{EMBEDDING_TIER_WEIGHT_PREFIX}_{t}", torch.from_numpy(layer))
    mlp_layers = all_layers[num_tiers:]
    put(NUM_MLP_LAYERS_KEY, torch.tensor([len(mlp_layers)], dtype=torch.int64))
    for index, layer in enumerate(mlp_layers):
        put(f"{MLP_LAYER_PREFIX}_{index}", torch.from_numpy(layer))

    if model.thermal_layout is not None:
        temps = torch.tensor(model.thermal_layout.temperatures, dtype=torch.float64)
        put(THERMAL_TEMPERATURES_KEY, temps)
    return state_dict


def model_from_weight_state_dict(
    tokenizer: ArrowTokenizer,
    state_dict: Mapping[str, torch.Tensor],
) -> LuxicalEmbeddingModel:
    version = int(_cpu_tensor(state_dict, "version")[0].item())
    if version not in SUPPORTED_MODEL_FORMAT_VERSIONS:
        supported = ", ".join(str(v) for v in SUPPORTED_MODEL_FORMAT_VERSIONS)
        raise NotImplementedError(
            f"Unsupported model version {version}. This code supports versions {supported}."
        )

    vocabulary_ngrams = _cpu_tensor(state_dict, "recognized_ngrams").numpy().copy()
    ngram_keys = _cpu_tensor(state_dict, "ngram_keys").numpy().copy()
    ngram_values = _cpu_tensor(state_dict, "ngram_vals").numpy().copy()
    idf_tensor = _cpu_tensor(state_dict, "idf_values")
    if idf_tensor.dtype != torch.float32:
        raise ValueError(
            f"Checkpoint idf_values must have dtype float32, got {idf_tensor.dtype}."
        )
    idf_values = idf_tensor.numpy().copy()

    if version == LEGACY_MODEL_FORMAT_VERSION:
        num_layers = int(_cpu_tensor(state_dict, "num_layers")[0].item())
        layers = [
            _f32_layer_tensor(state_dict, f"nn_layer_{i}") for i in range(num_layers)
        ]
        return _build_legacy_v1_model(
            tokenizer, vocabulary_ngrams, ngram_keys, ngram_values, idf_values, layers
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
    tier_layers = [
        _f32_layer_tensor(state_dict, f"{EMBEDDING_TIER_WEIGHT_PREFIX}_{t}")
        for t in range(len(tier_specs))
    ]
    num_mlp_layers = int(_cpu_tensor(state_dict, NUM_MLP_LAYERS_KEY)[0].item())
    mlp_layers = [
        _f32_layer_tensor(state_dict, f"{MLP_LAYER_PREFIX}_{i}")
        for i in range(num_mlp_layers)
    ]
    dense = SparseToDenseNetwork(
        embedding_tiers=tier_specs,
        tier_layers=tier_layers,
        dense_layers=mlp_layers,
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
        lexical_feature_extractor=LexicalFeatureExtractor(
            vocabulary_ngrams=vocabulary_ngrams,
            ngram_keys=ngram_keys,
            ngram_values=ngram_values,
            idf_values=idf_values,
        ),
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


def load_model(path: str | Path) -> LuxicalEmbeddingModel:
    loc = _normalize_uri(path)
    if is_legacy_npz_path(loc):
        return load_model_from_legacy_npz(loc)
    weights_uri, tokenizer_uri = resolve_safetensors_checkpoint_paths(loc)
    with open_text_path(tokenizer_uri, "r") as f:
        tokenizer = ArrowTokenizer(f.read())
    with open_binary_path(weights_uri, "rb") as f:
        state_dict = load_safetensors_bytes(f.read())
    return model_from_weight_state_dict(tokenizer, state_dict)


def load_model_from_legacy_npz(path: str | Path) -> LuxicalEmbeddingModel:
    loc = _normalize_uri(path)
    with open_binary_path(loc, "rb") as f, np.load(f, allow_pickle=False) as npzfile:
        version = int(npzfile["version"].item())
        if version != LEGACY_MODEL_FORMAT_VERSION:
            raise NotImplementedError(
                f"Unsupported model version {version}. Legacy npz supports version "
                f"{LEGACY_MODEL_FORMAT_VERSION}."
            )

        tokenizer = ArrowTokenizer(npzfile["tokenizer"].tobytes().decode("utf-8"))
        vocabulary_ngrams = npzfile["recognized_ngrams"]
        ngram_keys = npzfile["ngram_hash_to_ngram_idx_keys"]
        ngram_values = npzfile["ngram_hash_to_ngram_idx_values"]
        idf_values = npzfile["idf_values"]
        num_layers = int(npzfile["num_nn_layers"][0])
        layers = [npzfile[f"nn_layer_{index}"] for index in range(num_layers)]

    return _build_legacy_v1_model(
        tokenizer, vocabulary_ngrams, ngram_keys, ngram_values, idf_values, layers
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


_NUMBA_UNPACK_DICT: Any = None
_NUMBA_PACK_DICT: Any = None


def unpack_integer_dict(
    integer_dict: Any,
) -> tuple[NDArray[Any], NDArray[Any]]:
    global _NUMBA_UNPACK_DICT
    import numba

    key_dtype = numba.np.numpy_support.as_dtype(integer_dict._numba_type_.key_type)  # type: ignore[attr-defined]
    value_dtype = numba.np.numpy_support.as_dtype(integer_dict._numba_type_.value_type)  # type: ignore[attr-defined]
    keys = np.empty(len(integer_dict), dtype=key_dtype)
    values = np.empty(len(integer_dict), dtype=value_dtype)

    if _NUMBA_UNPACK_DICT is None:

        @numba.njit
        def _unpack(d: Any, ks: NDArray[Any], vs: NDArray[Any]) -> None:
            for index, (key, value) in enumerate(d.items()):
                ks[index] = key
                vs[index] = value

        _NUMBA_UNPACK_DICT = _unpack

    _NUMBA_UNPACK_DICT(integer_dict, keys, values)
    return keys, values


def pack_integer_dict(
    keys: NDArray[T_IntDictKey], values: NDArray[T_IntDictValue]
) -> Any:
    global _NUMBA_PACK_DICT
    import numba
    from numba.typed import Dict as NumbaTypedDict

    if len(keys) != len(values):
        raise ValueError("Keys and values must have matching lengths.")
    integer_dict = NumbaTypedDict.empty(
        key_type=numba.from_dtype(keys.dtype),
        value_type=numba.from_dtype(values.dtype),
        n_keys=len(keys),
    )

    if _NUMBA_PACK_DICT is None:

        @numba.njit
        def _pack(d: Any, ks: NDArray[Any], vs: NDArray[Any]) -> None:
            for key, value in zip(ks, vs):
                d[key] = value

        _NUMBA_PACK_DICT = _pack

    _NUMBA_PACK_DICT(integer_dict, keys, values)
    return integer_dict
