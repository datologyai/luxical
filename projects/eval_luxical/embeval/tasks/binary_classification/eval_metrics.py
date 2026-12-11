"""Evaluation metrics for binary classification."""

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score


def binary_classification_gini(
    y_true: NDArray[np.bool_] | NDArray[np.int32],
    y_score: NDArray[np.float32],
) -> float:
    """Compute Gini coefficient (2 * AUC - 1) for binary classification predictions.
    y_true must be binary (0/1 or bool)."""
    arr = np.asarray(y_true)
    if not np.array_equal(arr, arr.astype(bool).astype(np.int32)):
        raise ValueError("y_true must be binary (0/1 or bool)")
    auc = roc_auc_score(arr.astype(np.int32), y_score)
    return float(2 * auc - 1)
