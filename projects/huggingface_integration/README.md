# Huggingface Integration

Utilities for packaging LuxicalEmbeddingModel checkpoints as Hugging Face Transformers models and validating parity with the native Luxical pipeline.

## Luxical 1.x vs 2.x

The wrapper picks a code path from the **installed** `luxical` package version at import time (`luxical_hf_wrapper._LUXICAL_AT_LEAST_V2`).

- **Luxical 2** uses `luxical.checkpoints` weight tensors and `model_from_weight_state_dict` / `model_to_tensor_state_dict` for Hugging Face safetensors I/O. Export and load round-trips are expected to match the native v2 pipeline.
- **Luxical 1.x** may use `Embedder` / legacy `.npz` loading, optional `model_from_tensor_state_dict` when a 1.x build ships `luxical.checkpoints`, and does not expose `model_from_weight_state_dict`. Behavior depends on what that PyPI (or custom) build includes; bare 1.1.x without checkpoints cannot export safetensors the same way as v2.

Unit tests in this project assume **Luxical 2** (see `tests/test_huggingface_integration.py` below). Cross-environment checks against published 1.x use the script after that.

### Luxical One dual-version script

[`hf_dual_version_check_against_luxical_one.py`](hf_dual_version_check_against_luxical_one.py) is meant for a **Luxical One** legacy **`.npz`** (same file in both runs). It checks the wrapper’s version gate, prints **cosine similarity** between the lorem-ipsum embedding row and a **frozen reference** taken from **Luxical 1.1.2 + `Embedder`** on the Luxical One checkpoint `luxical_one_rc4.npz` (constant `_LOREM_IPSUM_EMBEDDING_REF_LUXICAL_ONE_V1` in the script—regenerate if that reference artifact or 1.x inference changes). On Luxical 2 it also checks checkpoint re-exports and runs a small HF export/load round-trip.

From the repository root:

**Luxical 1.x** (PEP 723 inline deps; PyPI `luxical<2`):

```shell
uv run --no-project projects/huggingface_integration/hf_dual_version_check_against_luxical_one.py --npz PATH_TO_LUXICAL_ONE.npz
```

**Luxical 2.x** (workspace env):

```shell
uv run python projects/huggingface_integration/hf_dual_version_check_against_luxical_one.py --npz PATH_TO_LUXICAL_ONE.npz
```

### Serializer re-export test (Luxical 2)

From the repository root:

```shell
uv run pytest projects/huggingface_integration/tests -q
```

## Layout

- `luxical_hf_wrapper.py` — Generic Hugging Face `PreTrainedModel` wrapper around LuxicalEmbeddingModel plus an all-in-one CLI for export and verification.
- `hf_dual_version_check_against_luxical_one.py` — Optional Luxical One `.npz` cross-check between Luxical 1.x (PyPI) and 2.x (workspace).
- `tests/test_huggingface_integration.py` — Hugging Face export/load parity vs the native v2 pipeline.

## Prerequisites

1. Fetch a reference checkpoint. New native Luxical checkpoints are a **directory** with `tokenizer.json` and `model.safetensors`; legacy native `.npz` checkpoints remain loadable.
2. Install runtime dependencies:
   - `luxical`
   - `transformers[torch]` (provides Transformers and PyTorch)
   - `safetensors` (installed transitively by Transformers, required for export)

## Exporting the Model

Produce a Hugging Face directory (defaults shown). The CLI accepts a native checkpoint **directory** (with `tokenizer.json` + `model.safetensors`), a legacy native `.npz`, or a compatible prior export directory:

``` shell
uv run python luxical_hf_wrapper.py export \
  --checkpoint /tmp/my_saved_luxical_model_dir \
  --output-dir /tmp/my_saved_luxical_model_hf
```

The export folder contains:
- `config.json` with `auto_map` so `AutoModel` can load the code
- `tokenizer.json` and `model.safetensors` (same layout as native Luxical checkpoints)
- `luxical_hf_wrapper.py` (the runtime model code for Hub/local use)
No separate native checkpoint tree is copied wholesale; weights are re-serialized. HF exports follow the same weight tensor schema as native Luxical `model.safetensors`.

## Verifying Parity

Run the verification command to confirm `AutoModel.from_pretrained(..., trust_remote_code=True)` matches LuxicalEmbeddingModel outputs. Any compatible Luxical checkpoint path may be used:

``` shell
uv run python luxical_hf_wrapper.py verify \
  --checkpoint /tmp/my_saved_luxical_model_dir \
  --export-dir /tmp/my_saved_luxical_model_hf
```

To consume the export directly:

``` python
from transformers import AutoModel
from pathlib import Path

# Load from the Huggingface Hub
hub_model = AutoModel.from_pretrained("datologyai/luxical-one", trust_remote_code=True)

# Load from a local export directory
local_dir = Path("/tmp/my_saved_luxical_model_hf").expanduser()
local_model = AutoModel.from_pretrained(local_dir, trust_remote_code=True)

emb = local_model(["Luxical integrates with Huggingface."]).embeddings
```
