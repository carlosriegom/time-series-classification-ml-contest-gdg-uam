"""v0 inference kernel: features -> MLP (1 hidden ReLU layer) -> argmax, in ONE numba call.

Standardization is folded into W1/b1 and the logit adjustment + decision biases into b2 at export
time (the v0 training script), so the decision is a plain argmax. stdlib + numpy + numba only.
"""

from __future__ import annotations

import numpy as np

from tsclf.features.v0 import compute_features
from tsclf.inference.runtime import NJIT_OPTS, njit


@njit(**NJIT_OPTS)
def predict_v0(series, sample_rate, level, group_code, buf, feat, hid, W1, b1, W2, b2):
    compute_features(series, sample_rate, level, group_code, buf, feat)
    F, H = W1.shape
    for j in range(H):
        hid[j] = b1[j]
    for i in range(F):
        f = feat[i]
        for j in range(H):
            hid[j] += f * W1[i, j]
    best, best_v = 0, -np.inf
    for k in range(W2.shape[1]):
        s = b2[k]
        for j in range(H):
            h = hid[j]
            if h > 0.0:
                s += h * W2[j, k]
        if s > best_v:
            best, best_v = k, s
    return best


def reference_predict(x_feat: np.ndarray, W1, b1, W2, b2) -> int:
    """numpy twin of the MLP part (for the parity test)."""
    h = np.maximum(x_feat @ W1 + b1, 0.0)
    return int(np.argmax(h @ W2 + b2))
