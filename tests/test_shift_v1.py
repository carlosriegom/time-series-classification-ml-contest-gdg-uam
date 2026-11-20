"""Shift model v1: parameter estimation by fixed rules and application (synthetic data)."""

import numpy as np
import pytest

from tsclf.data.shift_v1 import ShiftV1Params, apply_shift_v1, estimate_shift_v1

pytestmark = pytest.mark.fast


def _signals(n, seed, level_range=(-3, 3)):
    """Smooth AR(1) series in 4 channels, plus a level offset (like the contest data)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(n, 4, 256))
    x = np.zeros_like(e)
    for t in range(1, 256):
        x[..., t] = 0.8 * x[..., t - 1] + e[..., t]
    level = rng.uniform(*level_range, size=n)
    meta = {"level": level, "sample_rate": np.ones(n), "group": np.array(["B"] * n)}
    return x + level[:, None, None], meta


def test_params_round_trip():
    p = ShiftV1Params(
        (-4.0, 4.0),
        [0.1, 0.2, 0.15, 0.1],
        0.05,
        0.18,
        [1, 2],
        [1],
        [9.0, 30.0],
        0.5,
        {1: 10, 5: 2},
        {2: 0.8, 6: -0.9},
    )
    assert ShiftV1Params.from_dict(p.to_dict()) == p


def test_estimate_recovers_known_noise_and_level():
    rng = np.random.default_rng(1)
    train, tmeta = _signals(300, seed=2)
    labels = np.zeros(300, int)
    test, smeta = _signals(200, seed=3, level_range=(-4, 4))
    sd = 1.4826 * np.median(np.abs(test - np.median(test, -1, keepdims=True)), -1, keepdims=True)
    test = test + 0.15 * sd * rng.standard_t(3, size=test.shape)
    p = estimate_shift_v1(test, smeta, train, labels, tmeta, seed=0)
    assert all(abs(s - 0.15) <= 0.05 for s in p.noise_scale)
    assert p.level_range == (
        pytest.approx(smeta["level"].min()),
        pytest.approx(smeta["level"].max()),
    )
    assert p.common_share <= 0.2  # independent noise: little common-mode
    assert p.extra_gaps_per_ch == 0.0 and p.spike_rate < 0.05


def test_apply_follows_the_rules():
    x, meta = _signals(400, seed=4)
    labels = np.repeat(np.arange(8), 50)
    x[labels == 2, 3] += 2.0  # a class-2 ch3 offset to be removed
    p = ShiftV1Params(
        (-4.0, 4.0), [0.1] * 4, 0.0, 0.5, [1], [1], [20.0], 1.0, {3: 1}, {2: 0.0, 6: 0.0}
    )
    out, m = apply_shift_v1(x, labels, meta, p, seed=0)
    assert out.shape == x.shape and out.dtype == np.float32
    assert (m["level"] >= -4).all() and (m["level"] <= 4).all()
    assert not np.array_equal(m["level"], meta["level"])
    # no per-channel offset: medians move only by the level change
    before = np.median(x - meta["level"][:, None, None], -1)
    after = np.nanmedian(out - m["level"][:, None, None], -1)
    assert np.abs(after - before).mean() < 0.15
    assert 2.5 < np.isnan(out).sum() / (400 * 4) < 3.5  # ~1 gap of length 3 per channel
    assert x.dtype == np.float64 and not np.isnan(x).any()  # input untouched


def test_apply_removes_the_ch3_offset_of_classes_2_and_6():
    x, meta = _signals(160, seed=5)
    labels = np.repeat(np.arange(8), 20)
    mad3 = np.median(np.abs(x[:, 3] - np.median(x[:, 3], -1, keepdims=True)), -1)
    x[labels == 2, 3] += 0.9 * mad3[labels == 2, None]
    p = ShiftV1Params(
        (-3.0, 3.0), [0.0] * 4, 0.0, 0.0, [1], [1], [10.0], 0.0, {1: 1}, {2: 0.9, 6: -0.9}
    )
    out, m = apply_shift_v1(x, labels, meta, p, seed=0)
    off = np.median(out[:, 3] - m["level"][:, None], -1)
    assert abs(off[labels == 2].mean() - off[labels == 0].mean()) < 0.2
