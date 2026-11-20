"""Parity and robustness of the v0 feature kernel and MLP inference kernel."""

import numpy as np
import pytest

from tsclf.features.v0 import ACF_LAGS, LENGTH, N_CH, N_FEATURES, PER_CH, compute_features
from tsclf.inference.mlp_v0 import predict_v0, reference_predict

pytestmark = pytest.mark.fast


def feats(x, sr=1.0, lv=0.0, g=0):
    buf, out = np.empty((N_CH, LENGTH)), np.empty(N_FEATURES)
    compute_features(x, sr, lv, g, buf, out)
    return out


def reference_channel_features(z_raw: np.ndarray) -> np.ndarray:
    """numpy twin of the per-channel block for a clean (finite, spike-free) channel."""
    m, s = z_raw.mean(), z_raw.std()
    z = (z_raw - m) / s
    acf = [np.mean(z[:-lag] * z[lag:]) * (LENGTH - lag) / LENGTH for lag in ACF_LAGS]
    zc = np.mean((z[1:] > 0) != (z[:-1] > 0))
    rough = np.sqrt(np.mean(np.diff(z) ** 2))
    return np.r_[m / s, np.mean(z**3), np.mean(z**4) - 3, acf, zc, rough]


def test_feature_parity_on_clean_input():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(N_CH, LENGTH)), axis=1).astype(np.float32) * 0.3
    out = feats(x)
    for c in range(N_CH):
        ours = out[c * PER_CH + 2 : (c + 1) * PER_CH]
        ref = reference_channel_features(x[c].astype(np.float64))
        np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.robustness
def test_spike_and_nan_are_neutralised():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(N_CH, LENGTH)).astype(np.float32)
    clean = feats(x)
    dirty = x.copy()
    dirty[0, 100] = 500.0  # isolated spike
    spiky = feats(dirty)
    # one interpolated point barely moves the shape features; without despike kurtosis explodes
    assert abs(spiky[4] - clean[4]) < 0.2
    for case in (np.full_like(x, np.nan), np.full_like(x, np.inf), np.zeros_like(x)):
        assert np.isfinite(feats(case)).all()


def test_mlp_kernel_parity():
    rng = np.random.default_rng(2)
    W1, b1 = rng.normal(size=(N_FEATURES, 16)), rng.normal(size=16)
    W2, b2 = rng.normal(size=(16, 8)), rng.normal(size=8)
    buf, feat, hid = np.empty((N_CH, LENGTH)), np.empty(N_FEATURES), np.empty(16)
    for i in range(50):
        x = rng.normal(size=(N_CH, LENGTH)).astype(np.float32)
        y = predict_v0(x, 1.0, 0.5, i % 3, buf, feat, hid, W1, b1, W2, b2)
        assert y == reference_predict(feats(x, 1.0, 0.5, i % 3), W1, b1, W2, b2)
