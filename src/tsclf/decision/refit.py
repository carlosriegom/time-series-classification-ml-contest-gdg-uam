"""Refit the decision biases of an exported MLP artifact without retraining the network.

The export folds ``-log(prior) + decision biases`` into ``b2`` (the training scripts), so the
uniform-prior logits are the network output minus the stored biases, and new biases are folded
back with one subtraction and one addition. numpy only.
"""

from __future__ import annotations

import numpy as np

from tsclf.decision.policy import weights
from tsclf.metrics.score import class_rates, confusion_from_predictions


def uniform_logits(X, W1, b1, W2, b2, stored_bias) -> np.ndarray:
    """Uniform-prior logits ``(n, K)`` of an exported artifact for features ``X`` ``(n, F)``."""
    h = np.maximum(np.asarray(X, dtype=np.float64) @ W1 + b1, 0.0)
    return h @ W2 + (np.asarray(b2, dtype=np.float64) - np.asarray(stored_bias, dtype=np.float64))


def refold_bias(b2, stored_bias, new_bias) -> np.ndarray:
    """``b2`` with the stored decision biases replaced by ``new_bias``."""
    return (
        np.asarray(b2, dtype=np.float64)
        - np.asarray(stored_bias, dtype=np.float64)
        + np.asarray(new_bias, dtype=np.float64)
    )


def per_class_recall(y_true, y_pred, n_classes: int = 8) -> np.ndarray:
    return class_rates(confusion_from_predictions(y_true, y_pred, n_classes))[0]


def fallback_class(y_true, y_pred, n_classes: int = 8) -> int:
    """Class with the largest marginal weight ``W_k`` (the answer when ``predict`` fails)."""
    a, e = class_rates(confusion_from_predictions(y_true, y_pred, n_classes))
    return int(np.argmax(weights(a, e)[0]))
