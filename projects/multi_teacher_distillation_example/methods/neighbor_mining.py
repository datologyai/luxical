"""Gather neighbor indices from each teacher, including Matryoshka prefixes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F

DEFAULT_NEIGHBORS_PER_VIEW = 4
NEIGHBOR_QUERY_BATCH_SIZE = 256


def mine_multi_teacher_neighbors(
    teachers: Mapping[str, torch.Tensor],
    *,
    prefix_dims: Mapping[str, Sequence[int]] | None = None,
    neighbors_per_view: int = DEFAULT_NEIGHBORS_PER_VIEW,
) -> torch.Tensor:
    """Union neighbors from every teacher and any requested leading-dimension prefixes.

    Matryoshka teachers front-load their coordinates, so a prefix is a coarser view
    that surfaces different candidates. Prefixes at least as wide as their teacher
    add nothing and are skipped. Columns hold full views in teacher order, then
    prefix views in `prefix_dims` order. The returned neighbors enrich the batches;
    soft teacher targets decide whether each candidate is a positive or a negative.
    """
    if len(next(iter(teachers.values()))) < 2 or neighbors_per_view < 1:
        raise ValueError(
            "Mining needs at least two rows and positive neighbors per view."
        )
    prefix_dims = prefix_dims or {}
    if not set(prefix_dims) <= set(teachers) or any(
        width < 1 for widths in prefix_dims.values() for width in widths
    ):
        raise ValueError("Prefix widths must be positive and name known teachers.")
    views = [*teachers.values()]
    views.extend(
        teachers[name][:, :width]
        for name, widths in prefix_dims.items()
        for width in widths
        if width < teachers[name].shape[1]
    )
    neighbors = []
    for view in views:
        vectors = F.normalize(view.float(), dim=-1)
        rows = []
        for start in range(0, len(vectors), NEIGHBOR_QUERY_BATCH_SIZE):
            stop = min(start + NEIGHBOR_QUERY_BATCH_SIZE, len(vectors))
            scores = vectors[start:stop] @ vectors.T
            scores[
                torch.arange(stop - start, device=scores.device),
                torch.arange(start, stop, device=scores.device),
            ] = -torch.inf
            rows.append(
                scores.topk(min(neighbors_per_view, len(vectors) - 1), dim=1).indices
            )
        neighbors.append(torch.cat(rows))
    return torch.cat(neighbors, dim=1)
