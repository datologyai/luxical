"""Train several multi-teacher students and compare them on FineWeb-Edu.

Reads the caches written by step_1_prepare_data.py. The student reuses Luxical One's
tokenizer and ngram vocabulary. Only the sparse-to-dense projector is trained.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from numpy.typing import NDArray
from tqdm.auto import tqdm

from embeval import evaluate_binary_classification
from luxical import load_model
from luxical.builders import initialize_dense_network
from luxical.model import LuxicalEmbeddingModel
from methods.gram_matching import multi_teacher_gram_loss
from methods.pca_targets import multi_teacher_targets
from methods.relational_fusion import DistillationConfig, multi_teacher_loss
from luxical.sparse_to_dense import SparseToDenseNetwork
from luxical.training import (
    contrastive_distillation_loss,
    ensemble_teacher_embeddings,
    equal_beta_adamw,
    pointwise_teacher_loss,
    wsd_lr_schedule,
)
from common import (
    TEACHER_WEIGHTS,
    cache_dir,
    load_edu_split,
    load_teacher_matrix,
    edu_split_path,
    load_texts,
    luxical_one_checkpoint_path,
    leaf_embeddings_path,
    luxical_one_embeddings_path,
    results_dir,
    texts_path,
)

logger = logging.getLogger(__name__)

TRAIN_BATCH_SIZE = 512
TRAIN_EPOCHS = 5
LEARNING_RATE = 1e-3
LOSS_TEMPERATURE = 0.1
WARMUP_FRACTION = 0.05
DECAY_FRACTION = 0.1
STUDENT_INIT_SEED = 0
ORDER_SEED = 0
STUDENT_EMBED_BATCH_SIZE = 4096

Strategy = Literal[
    "similarity",
    "probability",
    "confidence",
    "gram",
    "pointwise",
    "pointwise_pca",
]
Fusion = Literal["similarity", "probability", "confidence"]
STRATEGIES: tuple[Strategy, ...] = (
    "similarity",
    "probability",
    "confidence",
    "gram",
    "pointwise",
    "pointwise_pca",
)


def projector_output_dims(network: SparseToDenseNetwork) -> tuple[int, ...]:
    return (
        network.embedding_tiers[0].embedding_dim,
        *(int(layer.shape[0]) for layer in network.dense_layers),
    )


def distillation_loss(
    strategy: Strategy,
    student: torch.Tensor,
    teachers: Mapping[str, torch.Tensor],
    targets: torch.Tensor | None,
) -> torch.Tensor:
    if strategy == "similarity":
        # Weighted concatenation makes the joint gram the weighted sum of teacher grams,
        # so the single-teacher contrastive loss matches similarity fusion.
        ensemble = ensemble_teacher_embeddings(teachers, TEACHER_WEIGHTS)
        return contrastive_distillation_loss(
            student_embedding_batch=student,
            teacher_embedding_batch=ensemble,
            loss_temperature=LOSS_TEMPERATURE,
        )
    if strategy == "gram":
        return multi_teacher_gram_loss(student, teachers, TEACHER_WEIGHTS)
    if strategy == "pointwise":
        ensemble = ensemble_teacher_embeddings(teachers, TEACHER_WEIGHTS)
        return pointwise_teacher_loss(student, ensemble)
    if strategy == "pointwise_pca":
        if targets is None:
            raise ValueError("pointwise_pca needs PCA targets.")
        return pointwise_teacher_loss(student, targets)
    fusion: Fusion = strategy
    return multi_teacher_loss(
        student,
        teachers,
        TEACHER_WEIGHTS,
        DistillationConfig(fusion=fusion),
    )


def train_student(
    student: LuxicalEmbeddingModel,
    texts: Sequence[str],
    luxical_one: NDArray[np.float32],
    leaf_mt: NDArray[np.float32],
    order: Sequence[int],
    strategy: Strategy,
    targets: torch.Tensor | None,
) -> None:
    optimizer = equal_beta_adamw(
        params=student.dense_projector.parameters(),
        lr=LEARNING_RATE,
    )
    num_steps = TRAIN_EPOCHS * ((len(order) + TRAIN_BATCH_SIZE - 1) // TRAIN_BATCH_SIZE)
    num_warmup = int(num_steps * WARMUP_FRACTION)
    num_decay = int(num_steps * DECAY_FRACTION)
    logger.info(
        "Training %s for %s steps (batch %s)",
        strategy,
        f"{num_steps:,}",
        f"{TRAIN_BATCH_SIZE:,}",
    )
    step = 0
    progress = tqdm(total=num_steps, desc=f"train {strategy}")
    for _epoch in range(TRAIN_EPOCHS):
        for start in range(0, len(order), TRAIN_BATCH_SIZE):
            batch_ids = order[start : start + TRAIN_BATCH_SIZE]
            batch_texts = [texts[index] for index in batch_ids]
            tokens = student.tokenize(batch_texts)
            lexical_features = student.lexical_featurize(tokens)
            sharded_features = student.shard_lexical_features(lexical_features)
            student_vectors = student.project_sparse_to_dense(sharded_features)
            teachers = {
                "luxical_one": torch.from_numpy(luxical_one[batch_ids]),
                "leaf_mt": torch.from_numpy(leaf_mt[batch_ids]),
            }
            batch_targets = None if targets is None else targets[batch_ids]
            current_lr = LEARNING_RATE * wsd_lr_schedule(
                step=step + 1,
                total_steps=num_steps,
                num_warmup=num_warmup,
                num_decay=num_decay,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            loss = distillation_loss(strategy, student_vectors, teachers, batch_targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            progress.update(1)
            if step == 1 or step % 20 == 0 or step == num_steps:
                logger.info(
                    "%s step %s loss %.4f lr %.3g",
                    strategy,
                    step,
                    loss.item(),
                    current_lr,
                )
    progress.close()


def ensemble_width(
    luxical_one: NDArray[np.float32], leaf_mt: NDArray[np.float32]
) -> int:
    """Width of one ensembled teacher row, including every teacher block."""
    probe = ensemble_teacher_embeddings(
        {
            "luxical_one": torch.from_numpy(luxical_one[:1]),
            "leaf_mt": torch.from_numpy(leaf_mt[:1]),
        },
        TEACHER_WEIGHTS,
    )
    return int(probe.shape[-1])


def student_output_dims(
    reference_dims: tuple[int, ...], strategy: Strategy, joint_width: int
) -> tuple[int, ...]:
    """Keep Luxical One's hidden sizes. Pointwise replaces the final width."""
    if strategy != "pointwise":
        return reference_dims
    return (*reference_dims[:-1], joint_width)


def fit_pointwise_targets(
    luxical_one: NDArray[np.float32],
    leaf_mt: NDArray[np.float32],
    output_dim: int,
) -> torch.Tensor:
    logger.info("Fitting %s-d PCA targets on both teachers", output_dim)
    return multi_teacher_targets(
        {
            "luxical_one": torch.from_numpy(luxical_one),
            "leaf_mt": torch.from_numpy(leaf_mt),
        },
        output_dim,
        TEACHER_WEIGHTS,
    )


def write_labeled_embeddings(
    path: Path, embeddings: NDArray[np.float32], labels: NDArray[np.float32]
) -> None:
    flat = pa.array(np.ascontiguousarray(embeddings.reshape(-1)), type=pa.float32())
    vectors = pa.FixedSizeListArray.from_arrays(flat, embeddings.shape[1])
    table = pa.table(
        {
            "embedding": vectors,
            "label": pa.array(np.ascontiguousarray(labels), type=pa.float32()),
        }
    )
    pq.write_table(table, path)


def evaluate_student(
    student: LuxicalEmbeddingModel,
    text_train: Sequence[str],
    text_test: Sequence[str],
    labels_train: NDArray[np.float32],
    labels_test: NDArray[np.float32],
    strategy: Strategy,
) -> dict[str, float | int | str]:
    logger.info("Embedding FineWeb-Edu with %s", strategy)
    train_embeddings = student.batch_embed_texts(
        text_train, batch_size=STUDENT_EMBED_BATCH_SIZE, progress_bars=True
    )
    test_embeddings = student.batch_embed_texts(
        text_test, batch_size=STUDENT_EMBED_BATCH_SIZE, progress_bars=True
    )
    train_path = cache_dir() / f"{strategy}_edu_train.parquet"
    test_path = cache_dir() / f"{strategy}_edu_test.parquet"
    write_labeled_embeddings(train_path, train_embeddings, labels_train)
    write_labeled_embeddings(test_path, test_embeddings, labels_test)
    result = evaluate_binary_classification(
        train_embeddings=train_path,
        test_embeddings=test_path,
    )
    metrics = result.metrics_frame().iloc[0].to_dict()
    metrics["strategy"] = strategy
    logger.info(
        "%s FineWeb-Edu Gini train %.4f test %.4f",
        strategy,
        metrics["gini_score_train"],
        metrics["gini_score_test"],
    )
    return metrics


def selected_strategies(argv: Sequence[str] | None = None) -> list[Strategy]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy",
        action="append",
        choices=STRATEGIES,
        required=True,
        dest="strategies",
        metavar="STRATEGY",
        help="Strategy to train. Repeat the flag to run more than one.",
    )
    args = parser.parse_args(argv)
    chosen: list[Strategy] = []
    for strategy in args.strategies:
        if strategy not in chosen:
            chosen.append(strategy)
    return chosen


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    strategies = selected_strategies()
    started = perf_counter()
    for required in (
        texts_path(),
        luxical_one_embeddings_path(),
        leaf_embeddings_path(),
        edu_split_path("train"),
        edu_split_path("test"),
    ):
        if not required.exists():
            raise FileNotFoundError(
                f"Missing {required}. Run step_1_prepare_data.py before step_2_compare_strategies.py."
            )

    texts = load_texts()
    luxical_one = load_teacher_matrix(luxical_one_embeddings_path())
    leaf_mt = load_teacher_matrix(leaf_embeddings_path())
    if len(texts) != len(luxical_one) or len(texts) != len(leaf_mt):
        raise ValueError("Cached texts and teacher embeddings have different lengths.")

    reference = load_model(luxical_one_checkpoint_path())
    output_dims = projector_output_dims(reference.dense_projector)
    input_dim = reference.dense_projector.input_dim
    tokenizer = reference.tokenizer
    extractor = reference.lexical_feature_extractor
    del reference

    joint_width = (
        ensemble_width(luxical_one, leaf_mt) if "pointwise" in strategies else 0
    )
    if joint_width:
        logger.info(
            "Pointwise student output dim %s matches the ensembled teachers",
            joint_width,
        )
    targets = (
        fit_pointwise_targets(luxical_one, leaf_mt, output_dims[-1])
        if "pointwise_pca" in strategies
        else None
    )
    order = torch.randperm(
        len(texts), generator=torch.Generator().manual_seed(ORDER_SEED)
    ).tolist()
    text_train, labels_train = load_edu_split("train")
    text_test, labels_test = load_edu_split("test")

    rows: list[dict[str, float | int | str]] = []
    for strategy in strategies:
        student_dims = student_output_dims(output_dims, strategy, joint_width)
        student = LuxicalEmbeddingModel(
            tokenizer=tokenizer,
            lexical_feature_extractor=extractor,
            dense_projector=initialize_dense_network(
                input_dim=input_dim,
                embedding_dim=student_dims[0],
                mlp_dims=student_dims[1:],
                seed=STUDENT_INIT_SEED,
            ),
        )
        train_student(
            student,
            texts,
            luxical_one,
            leaf_mt,
            order,
            strategy,
            targets if strategy == "pointwise_pca" else None,
        )
        rows.append(
            evaluate_student(
                student, text_train, text_test, labels_train, labels_test, strategy
            )
        )
        del student

    frame = pd.DataFrame(rows)[
        ["strategy", "gini_score_train", "gini_score_test", "n_train", "n_test"]
    ]
    out_path = results_dir() / "fineweb_edu.csv"
    if out_path.exists():
        previous = pd.read_csv(out_path)
        previous = previous[~previous["strategy"].isin(frame["strategy"])]
        frame = pd.concat([previous, frame], ignore_index=True)
    frame.to_csv(out_path, index=False)
    elapsed = perf_counter() - started
    logger.info("Wrote %s", out_path)
    logger.info("\n%s", frame.to_string(index=False))
    logger.info("step_2_compare_strategies finished in %.1f seconds", elapsed)


if __name__ == "__main__":
    main()
