"""Parity, invariances and robustness of the v1 feature kernel and its MLP inference kernel."""

import numpy as np
import pytest

from tsclf.features.v1 import (
    LENGTH,
    N_CH,
    N_FEATURES,
    N_SRC,
    PER_CH,
    PER_SRC,
    compute_features,
    features_batch,
    reference_features,
)
from tsclf.inference.mlp_v0 import reference_predict
from tsclf.inference.mlp_v1 import make_predictor, predict_v1, work_size

pytestmark = pytest.mark.fast
SRC = N_CH * PER_CH  # start of the ch0/ch1 block: dskew, dkurt, trev1, trev3, acfsq8


def feats(x, sr=1.0):
    buf, out = np.empty((N_CH, LENGTH)), np.empty(N_FEATURES)
    compute_features(np.asarray(x, dtype=np.float32), sr, buf, out)
    return out


def smooth(seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    return (np.cumsum(rng.normal(size=(N_CH, LENGTH)), axis=1) * scale).astype(np.float32)


def sawtooth(seed=0):
    """Slow rise, fast fall: clearly asymmetric under time reversal."""
    rng = np.random.default_rng(seed)
    t = np.arange(LENGTH)
    rows = [(t * (0.03 + 0.01 * c) + rng.uniform()) % 1.0 for c in range(N_CH)]
    return (np.array(rows) + 0.02 * rng.normal(size=(N_CH, LENGTH))).astype(np.float32)


def test_layout():
    assert N_FEATURES == 77 and N_FEATURES == SRC + N_SRC * PER_SRC + 6 + 1


def test_parity_with_the_numpy_reference():
    for seed in range(5):
        for x in (smooth(seed), sawtooth(seed)):
            np.testing.assert_allclose(
                feats(x, 2.0), reference_features(x, 2.0), rtol=1e-7, atol=1e-7
            )


def test_time_reversal_flips_the_asymmetry_features_only():
    x = sawtooth(1)
    a, b = feats(x), feats(x[:, ::-1].copy())
    for c in range(N_SRC):
        p = SRC + c * PER_SRC
        assert abs(a[p]) > 0.5 and abs(a[p + 2]) > 0.5 and abs(a[p + 3]) > 0.2
        np.testing.assert_allclose(b[[p, p + 2, p + 3]], -a[[p, p + 2, p + 3]], atol=1e-9)
        np.testing.assert_allclose(b[[p + 1, p + 4]], a[[p + 1, p + 4]], atol=1e-9)
    np.testing.assert_allclose(b[:SRC], a[:SRC], atol=1e-9)  # v0-style block is blind to it


def test_invariant_to_level_channel_offsets_and_scale():
    x = smooth(2)
    base = feats(x)
    offsets = np.array([[3.5], [-1.0], [0.25], [8.0]], dtype=np.float32)
    np.testing.assert_allclose(feats(x + 2.75), base, atol=2e-4)
    np.testing.assert_allclose(feats(x + offsets), base, atol=2e-4)
    np.testing.assert_allclose(feats(x * 4.0), base, atol=2e-4)


def test_meta_other_than_sample_rate_is_ignored():
    x = smooth(3)[None]
    a = features_batch(x, {"sample_rate": np.array([2.0]), "level": np.array([0.0])})
    b = features_batch(
        x, {"sample_rate": np.array([2.0]), "level": np.array([3.9]), "group": np.array(["C"])}
    )
    np.testing.assert_array_equal(a, b)
    assert a[0, -1] == 2.0


@pytest.mark.robustness
def test_degenerate_inputs_give_finite_features():
    x = smooth(4)
    spiky = x.copy()
    spiky[0, 100] = 500.0
    assert np.abs(feats(spiky) - feats(x)).max() < 0.2  # the despike neutralises it
    gaps = x.copy()
    gaps[1, 40:90] = np.nan
    gaps[3, 0] = np.inf
    cases = [gaps, np.full_like(x, np.nan), np.full_like(x, np.inf), -np.full_like(x, np.inf)]
    cases += [np.zeros_like(x), np.full_like(x, 7.0), x * 1e6, x * 1e30]
    for case in cases:
        out = feats(case)
        assert np.isfinite(out).all() and np.abs(out[:-1]).max() < 1e4


def test_mlp_kernel_parity():
    rng = np.random.default_rng(2)
    W1, b1 = rng.normal(size=(N_FEATURES, 16)), rng.normal(size=16)
    W2, b2 = rng.normal(size=(16, 8)), rng.normal(size=8)
    buf, feat, hid = np.empty((N_CH, LENGTH)), np.empty(N_FEATURES), np.empty(16)
    for i in range(50):
        x = rng.normal(size=(N_CH, LENGTH)).astype(np.float32)
        y = predict_v1(x, 1.0 + i % 2, buf, feat, hid, W1, b1, W2, b2)
        assert y == reference_predict(feats(x, 1.0 + i % 2), W1, b1, W2, b2)


def odd_inputs():
    rng = np.random.default_rng(11)
    xs = [rng.normal(size=(N_CH, LENGTH)).astype(np.float32) for _ in range(20)]
    xs += [smooth(s) for s in range(10)] + [sawtooth(s) for s in range(10)]
    for s in range(40):  # NaN gaps (start, middle, end), +-inf and spikes, like the test set
        x = smooth(100 + s, scale=0.1 * (1 + s % 5))
        for _ in range(rng.integers(0, 4)):
            c, a = rng.integers(N_CH), rng.integers(0, LENGTH)
            x[c, a : a + rng.integers(1, 60)] = np.nan
        if s % 3 == 0:
            x[rng.integers(N_CH), 0:5] = np.nan
        if s % 4 == 0:
            x[rng.integers(N_CH), -7:] = np.nan
        if s % 5 == 0:
            x[rng.integers(N_CH), rng.integers(LENGTH)] = np.inf * (-1) ** s
        for _ in range(rng.integers(0, 3)):
            x[rng.integers(N_CH), rng.integers(LENGTH)] += 80.0 * (-1) ** s
        xs.append(x)
    base = smooth(7)
    one_valid = np.full_like(base, np.nan)
    one_valid[:, 100] = 1.0
    xs += [np.full_like(base, np.nan), np.full_like(base, np.inf), np.zeros_like(base)]
    xs += [np.full_like(base, 7.0), one_valid, base * 1e6, base * 1e30, base * 1e-30]
    return xs


def test_fill_fast_is_the_reference_fill():
    from tsclf.features.v0 import _fill
    from tsclf.features.v1 import fill_fast

    ref, fast, nanfrac = np.empty((N_CH, LENGTH)), np.empty((N_CH, LENGTH)), np.empty(N_CH)
    for x in odd_inputs():
        _fill(x, ref, nanfrac)
        fast[:] = -123.0  # stale scratch must be fully overwritten
        fill_fast(x, fast)
        np.testing.assert_array_equal(fast, ref)


def test_features_fast_matches_features_into():
    from tsclf.features.v1 import TMP_SIZE, features_fast, features_into

    buf, tmp = np.empty((N_CH, LENGTH)), np.empty(TMP_SIZE)
    a, b = np.empty(N_FEATURES), np.empty(N_FEATURES)
    for i, x in enumerate(odd_inputs()):
        features_into(x, 1.0 + i % 2, buf, a, tmp)
        features_fast(x, 1.0 + i % 2, buf, b, tmp)
        np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("hidden", [16, 64])
def test_frozen_weight_kernels_match_predict_v1(hidden):
    rng = np.random.default_rng(5)
    W1, b1 = rng.normal(size=(N_FEATURES, hidden)), rng.normal(size=hidden)
    W2, b2 = rng.normal(size=(hidden, 8)), rng.normal(size=8)
    buf, feat, hid = np.empty((N_CH, LENGTH)), np.empty(N_FEATURES), np.empty(hidden)
    fast, ref = make_predictor(W1, b1, W2, b2), make_predictor(W1, b1, W2, b2, fast=False)
    f32 = make_predictor(W1, b1, W2, b2, float32_weights=True)
    work = np.zeros(work_size(hidden))
    n_f32_diff = 0
    for i, x in enumerate(odd_inputs()):
        sr = 1.0 + i % 2
        expected = predict_v1(x, sr, buf, feat, hid, W1, b1, W2, b2)
        for kernel in (fast, ref):
            work[:] = np.nan if i % 3 == 0 else 1e300  # stale state must not leak
            got = kernel(x, sr, work)
            assert type(got) is int and got == expected
        n_f32_diff += f32(x, sr, work) != expected
    assert n_f32_diff <= 1  # float32 weights: a rounding change, not another model
    # a non-finite sample_rate is the neutral 1.5 (what meta_scalars used to do)
    x = smooth(3)
    for bad in (np.nan, np.inf, -np.inf):
        assert fast(x, bad, work) == predict_v1(x, 1.5, buf, feat, hid, W1, b1, W2, b2)
