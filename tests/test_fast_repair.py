"""Kernel option ``fast_repair`` (experiment 20261112-fast-repair): bit-identical cleaning.

``fill_znorm_channel_fr`` marks the bad points as NaN in the copy pass and ``_repair_marked``
skips clean blocks of 8. Nothing may change but the speed: the cleaned channel, its log-sd, every
generated feature and every decision of the delivered model must be bit-identical to the
``fill_znorm_channel`` path, including the robustness inputs (all-NaN, +-inf, constant, huge).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_v2 import clean_inputs, odd_inputs

from tsclf.features.v2 import (
    LENGTH,
    N_CH,
    features_batch,
    fill_znorm_channel,
    fill_znorm_channel_fr,
    generate_source,
    normalize_spec,
)
from tsclf.inference.load import build_kernel

pytestmark = pytest.mark.fast

L = LENGTH
REPO = Path(__file__).resolve().parents[1]
F32_MAX = float(np.finfo(np.float32).max)


def edge_inputs() -> list[np.ndarray]:
    """Bad points on and around every block boundary, at both ends, dense, alternating, huge."""
    rng = np.random.default_rng(20261112)
    xs = []
    for start in (0, 1, 6, 7, 8, 9, 15, 16, 120, 247, 248, 249, 254, 255):
        for width in (1, 2, 7, 8, 9, 17):
            x = rng.normal(size=(N_CH, L)).astype(np.float32)
            x[0, start : start + width] = np.nan
            x[1, start : start + width] = 60.0  # spikes, not NaN
            x[2, start : start + width] = np.inf
            x[3, start] = -np.inf
            xs.append(x)
    for _ in range(200):  # random gaps and spikes anywhere
        x = rng.normal(size=(N_CH, L)).astype(np.float32) * rng.choice([1e-3, 1.0, 1e3])
        for c in range(N_CH):
            a = rng.integers(0, L)
            x[c, a : a + rng.integers(0, 30)] = np.nan
            x[c, rng.integers(0, L, rng.integers(0, 15))] *= 80.0
            if rng.uniform() < 0.2:
                x[c, rng.integers(0, L, 3)] = np.inf * rng.choice([-1, 1])
        xs.append(x)
    alt = rng.normal(size=(N_CH, L)).astype(np.float32)
    alt[:, ::2] = np.nan  # every other point bad
    xs.append(alt)
    one_good = np.full((N_CH, L), np.nan, np.float32)
    one_good[:, 0], one_good[1, :] = 1.0, np.nan
    one_good[1, L - 1] = 2.0  # a single good point at either end
    xs.append(one_good)
    big = (rng.normal(size=(N_CH, L)) * 1e38).clip(-F32_MAX, F32_MAX).astype(np.float32)
    big[:, 3::5] = np.nan
    xs += [big, np.full((N_CH, L), F32_MAX, np.float32), np.full((N_CH, L), -F32_MAX, np.float32)]
    return xs


INPUTS = clean_inputs() + odd_inputs() + edge_inputs()


def test_channel_function_is_bit_identical():
    b0, b1 = np.empty((N_CH + 1, L)), np.empty((N_CH + 1, L))
    with np.errstate(all="ignore"):
        for i, x in enumerate(INPUTS):
            for c in range(N_CH):
                r0 = fill_znorm_channel(x, c, b0)
                r1 = fill_znorm_channel_fr(x, c, b1)
                assert np.array_equal(b0[c], b1[c], equal_nan=True), (i, c)
                assert r0 == r1 or (np.isnan(r0) and np.isnan(r1)), (i, c, r0, r1)
                assert not np.isnan(b1[c]).any() or np.isnan(b0[c]).any(), (i, c)


def _delivered():
    """B5's config and weights, and its kernel options WITHOUT and WITH ``fast_repair`` (the
    delivered artifact itself enables it since the A/B of 68d2413: both are set explicitly so the
    comparison never degenerates into the new kernel against itself)."""
    art = REPO / "artifacts" / "current"
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    base = {**config["kernel_options"], "fast_repair": False}
    return config, np.load(art / "weights.npz"), base, {**base, "fast_repair": True}


def test_generated_features_are_bit_identical():
    config, _, base, fr = _delivered()
    spec = config["features"]
    X = np.stack(INPUTS)
    sr = np.where(np.arange(len(X)) % 2 == 0, 1.0, 2.0)
    with np.errstate(all="ignore"):
        F0 = features_batch(X, sr, spec, **base)
        F1 = features_batch(X, sr, spec, **fr)
    assert np.array_equal(F0, F1, equal_nan=True)
    assert np.isfinite(F1).all()


def test_delivered_decisions_and_logits_are_identical():
    config, w, _, _ = _delivered()
    k0, work0 = build_kernel(config, w, fast_repair=False)
    k1, work1 = build_kernel(config, w, fast_repair=True)
    with np.errstate(all="ignore"):
        for x in INPUTS:
            for sr in (1.0, 2.0):
                assert k0(x, sr, work0) == k1(x, sr, work1)
                assert np.array_equal(work0[-8:], work1[-8:])


def test_option_only_changes_the_cleaning_call_and_needs_fast_fill():
    config, _, base, fr = _delivered()
    spec = normalize_spec(config["features"])
    s0, n0 = generate_source(spec, **base)
    s1, n1 = generate_source(spec, **fr)
    assert n0 == n1
    assert s1 == s0.replace("fill_znorm_channel(", "fill_znorm_channel_fr(")
    assert s0 != s1
    with pytest.raises(ValueError, match="fast_fill"):
        generate_source(spec, fast_repair=True)
    assert config["kernel_options"].get("fast_repair") is True  # delivered since 68d2413
