# Luxical — lexical dense embeddings

![Luxical](./Luxical_logo.png)

Fast lexical embeddings built on token counts, TF–IDF, and compact sparse‑to‑dense MLPs.

Read the full story in our [Luxical 2.0 blog post](https://www.datologyai.com/blog/luxical-two) and [technical report](https://arxiv.org/abs/2612.17639). For background on the original English-only v1 release, see the [Luxical-One blog post](https://www.datologyai.com/blog/introducing-luxical-embeddings) and [Luxical-One model](https://huggingface.co/DatologyAI/luxical-one).

> :fast_forward: For the ***Quickest*** Start, check out our Luxical-Two models on HuggingFace (Apache-2.0):
> - [Luxical-Two](https://huggingface.co/DatologyAI/luxical-two) — general-purpose multilingual, code, and prose embeddings (`256d`)
> - [Luxical-Two Code LangID](https://huggingface.co/DatologyAI/luxical-two-code-langid) — fine-tuned programming language identification classifier
>
> *Note: Neither Luxical-One nor Luxical-Two was trained for asymmetric short-query search; we do not recommend using them off the shelf for query-to-document retrieval.*

> :warning: **NOTE:** No Planned Active Maintenance :warning:
> 
> This GitHub repository is made available for reproducibility and the advancement of scientific research into fast text embedding methods. At DatologyAI we are proudly committed to our customers, which unfortunately limits the time we have to actively monitor this repository, accept PRs, or otherwise maintain this project.

## Table of Contents

- [Quick Start](#quick-start)
  - [Installation](#installation)
  - [Using `sentence-transformers` or HuggingFace `transformers`](#using-sentence-transformers-or-huggingface-transformers)
  - [Using end-to-end fine-tuned classification models](#using-end-to-end-fine-tuned-classification-models)
  - [Using the native `luxical` package APIs](#using-the-native-luxical-package-apis)
  - [Head training and end-to-end GPU fine-tuning](#head-training-and-end-to-end-gpu-fine-tuning)
- [Architecture Notes](#architecture-notes)
- [Training](#training)
  - [Frequency-tiered embedding bags](#frequency-tiered-embedding-bags)
  - [Direct pointwise loss](#direct-pointwise-loss)
  - [Multiple teachers](#multiple-teachers)
- [Thermal embeddings](#thermal-embeddings)
- [CPU Threading and Containers](#cpu-threading-and-containers)
- [Development](#development)
- [Release Notes](#release-notes)

## Quick Start

### Installation

```shell
pip install luxical
```

Luxical now requires `torch` for both training and inference. Native checkpoints are
written as a **directory** containing `tokenizer.json` and `model.safetensors`
(`safetensors` format). Legacy native single-file `.npz` checkpoints remain loadable
for migration.

We currently support MacOS and Linux and Python versions 3.11, 3.12, 3.13, and 3.14. These limitations are due to the inclusion of compiled Rust extension code (`luxical._native`).

### Using `sentence-transformers` or HuggingFace `transformers`

Luxical checkpoints include inference wrappers for both `sentence-transformers` and `transformers`. Both integrations require the `luxical` package and use the same tensor serialization schema as native Luxical checkpoints.

```python
from sentence_transformers import SentenceTransformer

st_model = SentenceTransformer("DatologyAI/luxical-two", trust_remote_code=True)
emb = st_model.encode(["Luxical integrates with Sentence Transformers."])
```

```python
from pathlib import Path

from transformers import AutoModel

# Load from the HuggingFace Hub.
hub_model = AutoModel.from_pretrained("DatologyAI/luxical-two", trust_remote_code=True)

# Load from a local export directory.
local_dir = Path("~/Downloads/luxical_two_hf").expanduser()
local_model = AutoModel.from_pretrained(local_dir, trust_remote_code=True)

# Embed.
emb = hub_model(["Luxical integrates with HuggingFace."]).embeddings
```

### Using end-to-end fine-tuned classification models

End-to-end fine-tuned classifiers such as [`DatologyAI/luxical-two-code-langid`](https://huggingface.co/DatologyAI/luxical-two-code-langid) can be loaded directly with `AutoModelForSequenceClassification` (`luxical>=2.0.0`, `transformers`, and `safetensors` required; `trust_remote_code=True`):

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "DatologyAI/luxical-two-code-langid",
    trust_remote_code=True,
)

samples = [
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    'fn main() {\n    println!("hello world");\n}\n',
]

# High-level label + probability predictions
print(model.predict(samples))
# [{'label': 'python', 'score': ...}, {'label': 'rust', 'score': ...}]

# Top-k predictions
print(model.predict(samples, top_k=3))

# Raw logits (standard SequenceClassifierOutput)
logits = model(samples).logits
pred_labels = [model.config.id2label[i] for i in logits.argmax(dim=-1).tolist()]
```

### Using the native `luxical` package APIs

```python
from huggingface_hub import snapshot_download

import luxical
import luxical.misc_utils
import luxical.quantization

model = luxical.load_model(snapshot_download("DatologyAI/luxical-two"))
emb = model.batch_embed_texts(["Luxical goes", "very fast"], progress_bars=True)


# EXTRA
# Luxical models typically experience no quality degradation from uint8 quantization.
# Additionally, file-formats supporting dictionary-encoding-based compression
# (e.g. Parquet) may automatically compress roundtrip-quantized data by 4x.
emb_uint8 = luxical.quantization.fast_8bit_uniform_scalar_quantize(emb, limit=0.5)
emb_roundtrip = luxical.quantization.dequantize_8bit_uniform_scalar_quantized(
    emb_uint8, limit=0.5
)

# EXTRA
# Luxical ships with helper methods to integrate with pyarrow.
import pyarrow as pa
import pyarrow.parquet as pq

emb_pyarrow = luxical.misc_utils.numpy_ndarray_to_pyarrow_fixed_size_list_array(
    emb_roundtrip
)
emb_table = pa.table(
    {
        "document_id": ["doc_1", "doc_2"],
        "embedding": emb_pyarrow,
    }
)
pq.write_table(emb_table, "fast_and_small_embeddings.parquet")
```

`luxical.load_model(...)` accepts:
- legacy native `.npz` checkpoints
- checkpoint **directories** that contain `tokenizer.json` and `model.safetensors`
  (including Hugging Face exports that follow that layout)

Pass the **directory**, not the inner `model.safetensors` path alone.

### Head training and end-to-end GPU fine-tuning

Because Luxical 2.0 runs on a single PyTorch `SparseToDenseNetwork`, you can train lightweight heads on precomputed CPU embeddings or fine-tune the projector end-to-end on GPU:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from luxical import load_model

model = load_model(snapshot_download("DatologyAI/luxical-two"))
dim = model.dense_projector.output_dim
head = nn.Sequential(nn.Linear(dim, 384), nn.ReLU(), nn.Linear(384, num_classes))

# 1. Train a classification head on precomputed CPU embeddings (single step).
embs_np = model.batch_embed_texts(all_docs)  # batched CPU inference -> NumPy
head_opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
loss = F.cross_entropy(head(torch.from_numpy(embs_np[:batch_size])), labels[:batch_size])
head_opt.zero_grad()
loss.backward()
head_opt.step()

# 2. End-to-end classifier fine-tuning on GPU (single step).
model.dense_projector.to("cuda").train()  # CPU featurizer feeds GPU projector
head.to("cuda").train()
ft_opt = torch.optim.AdamW(
    [*model.dense_projector.parameters(), *head.parameters()], lr=1e-4
)
embs = model.embed_texts(batch_docs)  # differentiable tensor on projector's device
loss = F.cross_entropy(head(embs), batch_labels.to("cuda"))
ft_opt.zero_grad()
loss.backward()
ft_opt.step()
```

## Architecture Notes

### Lexical + Dense
Luxical uses *lexical* (word-based) features. To do this, it tokenizes input text and constructs a Term Frequency (TF) representation over the tokens (aka a "bag of words" featurization). It then applies an Inverse Document Frequency (IDF) scaling and L2 normalization to produce a sparse unit vector.

Luxical is not fully lexical, though. After constructing the sparse unit vector of TF-IDF features, a small feed-forward ReLU neural network maps these features to a dense, normalized embedding.

### Sparse‑by‑dense Is Fast
Consider a sparse feature vector and a dense weight matrix. Multiplying them involves only the columns corresponding to nonzero entries in the sparse vector:

$$
\begin{aligned}
\mathbf{s} &= \begin{bmatrix} 0 & s_2 & 0 & 0 & s_5 & 0 \end{bmatrix}^{\intercal} \\
A &= \begin{bmatrix} \mathbf{a_1} & \mathbf{a_2} & \mathbf{a_3} & \mathbf{a_4} & \mathbf{a_5} & \mathbf{a_6} \end{bmatrix} \\
A\mathbf{s} &= s_1\,\mathbf{a_1} + s_2\,\mathbf{a_2} + s_3\,\mathbf{a_3} + s_4\,\mathbf{a_4} + s_5\,\mathbf{a_5} + s_6\,\mathbf{a_6} \\
&= s_2\,\mathbf{a_2} + s_5\,\mathbf{a_5}
\end{aligned}
$$

Specifically, only the columns in $A$ corresponding to nonzero entries in $\mathbf{s}$ contribute to the operation. Luxical now implements this first sparse layer with torch `nn.EmbeddingBag`, which keeps training, native inference, and Hugging Face exports on the same runtime path.

### A Focus On Efficiency
- Torch `nn.EmbeddingBag` handles the first sparse-to-dense projection with a single canonical runtime and **linear vocabulary pooling** (dropping v1's post-pooling ReLU before the MLP).
  - **Block-sparse vocabulary embeddings** (`num_embedding_shards > 1`) route vocabulary rows across $N$ disjoint output slices of width $d$ and concatenate their pooled sums into an $N \cdot d$ linear Layer-0 vector—reducing within-document collisions at zero extra weights or gather FLOPs.
  - **Frequency-aware block-sparse vocabulary embeddings** (`embedding_tiers=[EmbeddingTierSpec(...), ...]`) partition the vocabulary from head to tail into tiers of decreasing vector width $d_t$ with calibrated equal-norm initialization across tiers, allocating wider vectors to frequent head n-grams.
- Custom efficient IDF-scaling code avoids performance penalty from IDF-scaling
    - Another approach to speeding up this step would be fusing the IDF-scaling weights directly into the model weights. If $A$ is the dense-to-sparse projection matrix, $\mathbf{b}$ is the IDF weight vector, and $\mathbf{x}$ is the sparse bag-of-words vector, we can IDF-scale the projection matrix $A$, i.e. matmul ordering $(A\,\mathrm{diag}(\mathbf{b}))\,\mathbf{x}$ instead of IDF-scaling the input, i.e. matmul ordering $A\,(\mathrm{diag}(\mathbf{b})\,\mathbf{x})$. Although this lets us scale the weights once ahead of time for all inputs, this fusion complexifies the implementation of training because it changes the parameterization of the model and thus affects the trajectory of gradient-based optimization. Our fast scaling code sidesteps this issue.
- Shallow MLP with ReLU and normalization between layers provides more representation power basically for free.
    - A shallow network with nonlinearity provides noticeably better embedding quality at modest compute. The additional FLOPs cost is small compared with tokenization overhead, so our small MLP addition retains CPU‑friendly performance while improving accuracy over a single linear projection.

## Training

Luxical generally uses a simple distillation objective to match a teacher model's pairwise similarities.

Core ideas:
- Compute Gram matrices for student and teacher mini‑batches.
- Remove the self‑similarity diagonal to avoid trivial peaks.
- Apply temperature scaling and compute KL divergence (`log_target=True`).

Relevant functions: `remove_diagonal`, `contrastive_distillation_loss` in `src/luxical/training.py`.

Pseudo‑code:

```python
tau = 0.05  # Set the temperature.
S = normalize(student(X))        # [B, D_student]
T = normalize(teacher(X))        # [B, D_teacher]
G_s = S @ S.T
G_t = T @ T.T
G_s = remove_diagonal(G_s)
G_t = remove_diagonal(G_t)
loss = tau**2 * KLDiv(log_softmax(G_s/tau), log_softmax(G_t/tau))
```

See [`./projects/luxical_one`](./projects/luxical_one/) for example training code that walks through the steps of:
1. Embedding a training corpus with a teacher model.
2. Identifying a body of common ngrams from a training corpus and determining approximate inverse-document-frequency scaling for these terms.
3. Training the core embedder parameters via knowledge distillation.

### Frequency-tiered embedding bags

To allocate higher per-ngram dimensionality to frequent head n-grams and sublinearly stepped-down widths to rare Zipf octaves, pass `embedding_tiers` (constructed directly or via `octave_embedding_tiers`) alongside `mlp_dims`:

```python
from luxical import (
    VocabularySelectionConfig,
    build_model_from_ngram_summary,
    octave_embedding_tiers,
)

tiers = octave_embedding_tiers(
    3_000_000,
    head_vocab_size=32_000,
    head_dim=480,
    dim_decay=0.82,
    dim_multiple=16,
    min_dim=96,
)
model = build_model_from_ngram_summary(
    ngram_summary=summary,
    tokenizer=tokenizer,
    vocab_selection_config=VocabularySelectionConfig(max_vocab_size=3_000_000),
    embedding_tiers=tiers,
    mlp_dims=(2048, 2048, 256),
)
```

If `min_ngram_count` filters the selected vocabulary below `max_vocab_size`, `build_model_from_ngram_summary` automatically trims `embedding_tiers` from the rarest tail tier first via `fit_tiers_to_vocab_size`.

### Direct pointwise loss

When the student and teacher already share a width, you can use pointwise loss to directly align each student vector to the teacher vector for the same example. 

This loss compares coordinates, not pairwise similarities, so the vector sizes must be equal between teacher and student.

```python
from luxical.training import pointwise_teacher_loss

loss = pointwise_teacher_loss(student_embeddings, teacher_embeddings)
```

The loss is the mean of `1 - cosine_similarity` over the batch. Cosine similarity normalizes each row.

### Multiple teachers

Teachers use independent coordinate spaces and may have different embedding widths.
Pass aligned rows and named, nonnegative weights to combine any number of teachers,
then distill with the usual contrastive loss. Normalize the student rows first, as
in the pseudo-code above. The ensemble already returns unit rows.

```python
from luxical.training import contrastive_distillation_loss, ensemble_teacher_embeddings

teachers = {"bge": bge_vectors, "gemma": gemma_vectors, "extra": extra_vectors}
weights = {"bge": 0.64, "gemma": 0.16, "extra": 0.20}
loss_temperature = 3.0
joint = ensemble_teacher_embeddings(teachers, weights)
loss = contrastive_distillation_loss(student_vectors, joint, loss_temperature)
```

Weights are normalized to sum to one. The concatenation scales each unit-normalized
teacher block by its square-root weight, so dot products equal weighted teacher
cosines. See
[`projects/multi_teacher_distillation_example`](./projects/multi_teacher_distillation_example/)
for more complex recipes such as applying PCA to ensembled teacher vectors, using l2 distance to
match gram matrices, and other multi-teacher distillation objectives.

## Thermal embeddings

Thermal embeddings divide the student output into equal-width bands distilled at
different positive temperatures. Every band learns from the **same full teacher
similarity matrix**; teacher and student embedding widths can differ. Temperatures
are training settings, and task-to-band choices should be established by evaluation.

```python
from luxical import build_model_from_ngram_summary, distillation_loss

model = build_model_from_ngram_summary(
    ngram_summary=summary,
    tokenizer=tokenizer,
    embedding_dim=192,
    mlp_dims=[2048, 192],
    thermal_temperatures=(0.01, 0.1),
)
sharded = model.shard_lexical_features(model.lexical_featurize(batch_tokens)).to(device)
loss = distillation_loss(model, sharded, teacher_embeddings)
```

`thermal_contrastive_distillation_loss` (and `distillation_loss`) L2-normalizes each thermal band to unit norm `1.0` internally, so passing `model.project_sparse_to_dense(sharded)` or raw projector outputs works directly without the `1 / sqrt(num_bands)` inference scaling attenuating training logits.

Thermal model embedding methods return an equal-weight combination of individually
normalized bands. To use a band or a custom combination, use the saved layout:

```python
from luxical import combine_thermal_bands

embeddings = model.embed_texts(["luxical sparse runtime", "dense model"])
layout = model.thermal_layout
first_band = layout.band_embeddings(embeddings, 0)
combined = combine_thermal_bands(
    embeddings, layout.num_bands, bands=[0, 1], weights=[1.0, 3.0],
)
```

`combine_thermal_bands` works on tensors. It normalizes each selected band and scales
its coordinates by the square root of its share of the total weight. For nonzero
bands, the combined dot product is the weighted average of their cosine similarities
(25%/75% in the example), and the output already has unit L2 norm. Zero bands stay
zero and can leave the output with a smaller norm.

The layout round-trips through safetensors and Hugging Face checkpoints. New
checkpoints write format version 4 (`embedder.embedding_tier_specs`, per-tier
weights, and MLP layers, with un-tiered models represented as a single tier).
Legacy version 1 checkpoints (both safetensors and `.npz` files) remain readable.
There is no built-in mapping from temperatures to downstream tasks, and zero
temperatures are not supported.

## CPU Threading and Containers

On a laptop or a dedicated single-job workstation, Luxical requires **no thread configuration**: tokenization, lexical featurization, CSR sharding, and dense projection automatically scale across available CPU cores.

When running inside **Docker or Kubernetes on a slice of a larger host** (e.g., `docker run --cpus=8` or K8s CPU requests/limits without static CPUset pinning) or co-locating multiple GPU jobs on one machine, Linux CFS throttles CPU *time* while still exposing the entire host's logical core count (often 64–192 vCPUs) to user-space runtimes. Left uncapped, each container spawns full-host worker pools that contend on barriers and CPU caches.

Rather than mutating global runtime state behind other libraries' backs, Luxical honors the standard environment variables of its underlying runtimes (set before starting Python):

```shell
export RAYON_NUM_THREADS=8   # Rust Rayon pool in luxical._native (tokenization, TF-IDF, shard_csr, n-gram summaries)
export OMP_NUM_THREADS=8     # PyTorch CPU intra-op pool (EmbeddingBag / MLP on CPU) and PyArrow
```

During GPU training—where the dense forward/backward pass runs on CUDA while CPU cores handle tokenization and lexical featurization—you can keep `RAYON_NUM_THREADS` matched to your container's CPU budget and call `torch.set_num_threads(1)` (or `2`) so idle PyTorch CPU threads stay out of the way.

## Development

### Setup

- Install `just` and set up the dev environment:
  - macOS: `brew install just`
  - Ubuntu: `sudo apt-get install -y just`
- For Rust builds (`luxical._native`):
  - macOS: install the Rust toolchain locally.
  - Linux wheels: Docker is required for manylinux targets.
- Helpful commands:
  - `just help` — list tasks
  - `just setup-dev` — create the Python env for development
  - `just build-native` — rebuild the Rust extension in-place (release mode)
  - `just lint` — check Rust (`cargo fmt`, `cargo clippy`) and Python (`ruff`, `pyright`)
  - `just test` — run Rust (`cargo test`) and Python (`pytest`) tests


### Release Checklist
1) Choose patch/minor/major version.
2) Bump version in `Cargo.toml` (`[package].version = "X.Y.Z"`; `pyproject.toml` reads it dynamically via `maturin`).
3) Update `README.md` with a dated entry for Luxical updates.
4) Build wheels (see below).
5) Publish to PyPI (see below).
6) Optional: tag version and push tags, e.g. `git tag vX.Y.Z` followed by `git push --tags`.

For steps 4 & 5 you would run `just clean build-all-wheels publish-wheel-luxical`.

### Versioning
`Cargo.toml` is the single source of truth for the `luxical` version (`[package].version = "X.Y.Z"`), and `from luxical import __version__` reads it from installed package metadata.

### Building Wheels

`luxical` ships `abi3-py311` wheels (one wheel per OS/arch covers CPython 3.11+):
- Local wheel: `just build-luxical`
- macOS wheels (`aarch64` + `x86_64`): `just build-luxical-macos-local`
- Linux wheels via Docker (`x86_64` + `aarch64`): `just build-luxical-linux-cross`
- All wheels: `just build-all-wheels`
- Publish to the configured index: `just publish-wheel-luxical`

### Pushing to PyPI

Get an API token from PyPI (under the [account settings](https://pypi.org/manage/account/) page). Add it to your `~/.pypirc`

```conf
# Contents of ~/.pypirc
[testpypi]
  repository = https://test.pypi.org/legacy/
  username = __token__
  password = pypi-<something>
[pypi]
  repository = https://upload.pypi.org/legacy/
  username = __token__
  password = pypi-<something>
```

``` shell
just publish-wheel-luxical
```

## Release Notes

### v3.0.0rc2 — 2026-12-31

Luxical 3.0 is a major native-runtime rewrite and architecture expansion:

- **All-in-one Rust + Python package (`luxical._native`)**: Subsumes `arrow-tokenize` directly into `luxical` as a single `maturin` (`cp311-abi3`) wheel covering Python 3.11–3.14, and completely removes `numba` / `llvmlite` (zero JIT cold-start penalty).
- **Fused Rayon featurization & runtime-dispatched SIMD CPU kernels**: Combines tokenization, 64-bit FNV-1a open-addressing vocabulary lookup, TF-IDF L2 normalization, and parallel tiered CSR sharding in native Rust (`NativeFeaturizer`), plus shared runtime-dispatched AVX2+FMA (`x86_64`) and NEON (`aarch64`) `u8` widening kernels.
- **Asymmetric `uint8` Layer-0 `SparseTieredEmbeddingBag` & slim v5 checkpoints**: Supports quantized `uint8` Layer-0 embedding tables on CPU (Rust `pulp`) and CUDA (Triton), and introduces format version 5 (`CURRENT_MODEL_FORMAT_VERSION = 5`) safetensors checkpoints omitting redundant lexical hash tables by default.
- **Hybrid sequence modeling (`SequenceEncoder`)**: Adds an optional bidirectional write-gated signed linear-recurrence encoder (inspired by MinGRU) with document-query pooling, `TiedNgramEmbedder`, and explicit `SequenceLookupTable` precomputation for fast CPU inference (streaming Rust CPU kernels + fused Triton GPU scan+pool, serialized in v5 checkpoints).
- **Rust Space-Saving n-gram summarization & merging**: Ports `space_saving_ngram_summary` (with O(1) small-count indexing, Rayon sharding, and parallel Floyd O(k) per-document sampling) and `merge_summaries` into `luxical._native`; retires `capacity_limited_ngram_summary`.
- **Geometric `0.82×` octave tier defaults**: Updates `octave_embedding_tiers` to default to geometric per-octave width decay (rounded to multiples of 16), preserving legacy linear `step_dim` support.

### v2.0.0 — 2026-12-14

Luxical 2.0 is a major release and structural refresh of the library compared to
[`v1.1.2`](https://github.com/datologyai/luxical/commit/1e6a324a109cd21a8e21b5b986144cc4e4845838)
(the v1.1.x line).

- **Focused core API**: Centers on a smaller, project-agnostic surface
  (`LuxicalEmbeddingModel`, `LexicalFeatureExtractor`, `SparseToDenseNetwork`,
  `build_model_from_ngram_summary`, `load_model` / `save_model`). Luxical One
  recipe scripts move to `projects/luxical_one`.
- **Frequency-aware block-sparse `SparseTieredEmbeddingBag` & PyTorch backend**:
  Replaces the legacy custom sparse CSR layers with a PyTorch `EmbeddingBag`
  stack using linear vocabulary pooling and supporting single-tier (`T = 1`) and
  frequency-aware multi-tier (`T >= 2`) block-sparse Layer-0 projections
  (`octave_embedding_tiers`, `fit_tiers_to_vocab_size`, `mlp_dims`) with
  calibrated equal-norm initialization. **PyTorch is now required** for both
  training and inference.
- **Thermal embeddings & multi-teacher distillation**: Adds
  `ThermalEmbeddingLayout`, `combine_thermal_bands`, and `distillation_loss` for
  multi-temperature embeddings with shared teacher geometry, plus
  `ensemble_teacher_embeddings` and pointwise distillation helpers.
- **Format v4 safetensors checkpoints & lock-free snapshots**: Native checkpoints
  are now a directory containing `tokenizer.json` and `model.safetensors`
  (format version 4, supporting local paths and `fsspec` remote URIs), with
  `CheckpointSnapshot` (`snapshot_model` / `save_checkpoint_snapshot`) for
  non-blocking background writes. Legacy version 1 checkpoints (both `.npz` and
  safetensors) remain loadable.
- **Hugging Face & Sentence Transformers wrappers**: Adds a
  `sentence-transformers` `InputModule` wrapper
  (`projects/huggingface_integration/luxical_st_wrapper.py`) alongside hardened
  `transformers` `AutoModel` loading.
- **Faster tokenization, Python 3.14 support, and parallel n-gram summaries**:
  Pins `arrow-tokenize>=2.0.0` (built on `tokenizers` 1.0 with `cp311-abi3`
  wheels covering Python 3.11–3.14), adds `capacity_limited_ngram_summary` with
  multi-shard parallel counting and per-document n-gram sampling, and adds a
  bounded `numba.get_num_threads()` worker pool in `bow_matrix_ngrams` /
  `bow_matrix_unigrams`.
- **Evaluation suite (`embeval` 0.4.0)**: Adds `projects/eval_luxical/` with
  `embeval` (binary/multiclass/multilabel classification probes, joint
  projector+head CPU fine-tuning, paired document matching with dense and
  character n-gram lexical baselines, IR retrieval, and in-memory `pa.Table`
  support) and deterministic dataset preparation scripts under `evaluations/`.

### v1.1.2 - 2025-11-24
- Clarify upper limit of supported Python versions in `pyproject.toml`

### v1.1.1 - 2025-11-24
- Correct license metadata in `pyproject.toml`

### v1.1.0 — 2025-11-24
- Public release

### v1.0.0 — 2025-09-22
- Initialize release notes and publishing workflow (internal).
