"""Kernel variants of experiment 20261111-cold-latency (``fast_fill``, ``fuse_lags``,
``w1_int16``): same features as the delivered generator, defaults untouched."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_v2 import ALL_OPS, odd_inputs, reference, smooth

from tsclf.features.v2 import (
    AUX_SHAPE,
    LENGTH,
    N_CH,
    fill_channel,
    fill_znorm_channel,
    generate_source,
    make_features,
    make_predictor_v2,
    n_outputs,
    quantize_int16,
)
from tsclf.inference.load import build_kernel

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[1]
L = LENGTH
OPTIONS = [{"fast_fill": True}, {"fuse_lags": True}, {"fast_fill": True, "fuse_lags": True}]
# several acf/acfsq ops on the same channel, a channel subset, and a lag beyond the padding
LAG_SPEC = [
    {"op": "rel_logstd", "ch": [1, 3], "ref_ch": [1, 3]},
    {"op": "acf", "ch": [1, 3], "lags": [1, 2, 7, 32]},
    {"op": "acfsq", "ch": [1, 3], "lag": 8},
    {"op": "moments", "ch": [1]},
    {"op": "acfsq", "ch": [1], "lag": 2},
    {"op": "acf", "ch": [3], "lags": [250, 5]},  # 250 > padding: per-lag loops for ch 3
    {"op": "acfsq", "ch": [3], "lag": 32},
    {"op": "sample_rate"},
]


def run(spec, x, sr=2.0, **opts):
    fn, n = make_features(spec, **opts)
    buf, dz, out = np.empty((N_CH, L)), np.empty(AUX_SHAPE), np.full(n, -99.0)
    fn(np.asarray(x, dtype=np.float32), sr, buf, dz, out)
    return out, buf


def test_defaults_generate_the_delivered_source():
    for spec in (ALL_OPS, LAG_SPEC):
        src = generate_source(spec)[0]
        assert src == generate_source(spec, fast_fill=False, fuse_lags=False)[0]
        assert "fill_znorm_channel" not in src and "zr[t] = buf" not in src
        assert "fill_znorm_channel" in generate_source(spec, fast_fill=True)[0]


def test_fill_znorm_channel_is_fill_then_znorm():
    ref, got = np.empty((N_CH, L)), np.empty((N_CH, L))
    for x in odd_inputs():
        for c in range(N_CH):
            fill_channel(x, c, ref)
            ls = fill_znorm_channel(x, c, got)
            v = ref[c]
            m = v.sum() / L
            sd = np.sqrt(((v - m) ** 2).sum() / L)
            z = (v - m) * (1.0 / sd if sd > 1e-9 else 0.0)
            np.testing.assert_allclose(got[c], z, rtol=1e-12, atol=1e-12)
            assert abs(ls - np.log(sd + 1e-6)) <= 1e-12


@pytest.mark.parametrize(
    "opts", [pytest.param(o, marks=[] if len(o) == 2 else [pytest.mark.slow]) for o in OPTIONS]
)
@pytest.mark.parametrize("spec", [ALL_OPS, LAG_SPEC], ids=["all_ops", "lags"])
def test_variants_match_the_delivered_features_and_numpy(spec, opts):
    with np.errstate(all="ignore"):
        for i, x in enumerate(odd_inputs()):
            base, _ = run(spec, x, 1.0 + i % 2)
            got, _ = run(spec, x, 1.0 + i % 2, **opts)
            np.testing.assert_allclose(got, base, rtol=1e-12, atol=1e-12)
            assert np.isfinite(got).all() and (got != -99.0).all()
            ref = reference(x, 1.0 + i % 2, spec)
            ref[~np.isfinite(ref)] = 0.0
            np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-9)


def test_fused_lags_are_one_loop_per_channel():
    src = generate_source(LAG_SPEC, fuse_lags=True)[0]
    # ch 1: acf (4 lags) + acfsq (8, 2) fused; ch 3: acfsq (8, 32) fused, acf with lag 250 not
    assert src.count("zr[t] = buf[1, t]\n") == 1 and src.count("zr[t] = buf[1, t] * buf[1, t]") == 1
    assert src.count("zr[t] = buf[3, t] * buf[3, t]") == 1 and "zr[t] = buf[3, t]\n" not in src
    assert "for t in range(L - 250):" in src and "for t in range(L - 5):" in src


def test_int16_weights_are_a_tight_quantisation():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(53, 64)).astype(np.float32)
    W[:, 3] = 0.0
    Q, s = quantize_int16(W)
    assert Q.dtype == np.int16 and s.shape == (64,)
    assert np.all(np.abs(Q * s - W) <= s / 2 + 1e-12)


@pytest.mark.slow  # off the delivered path (int16 rejected; exploratory spec)
def test_int16_predictor_logits_stay_close():
    art = REPO / "artifacts" / "current"
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    w = np.load(art / "weights.npz")
    k0, w0 = build_kernel(config, w)
    k1, w1 = build_kernel(config, w, w1_int16=True, fast_fill=True, fuse_lags=True)
    K = int(w["W2"].shape[1])
    xs = odd_inputs() + [smooth(900 + s, scale=0.5) for s in range(50)]
    for i, x in enumerate(xs):
        k0(x, 1.0 + i % 2, w0)
        k1(x, 1.0 + i % 2, w1)
        np.testing.assert_allclose(w1[-K:], w0[-K:], atol=0.05)


@pytest.mark.slow  # off the delivered path (int16 rejected; exploratory spec)
def test_spec_with_extra_acfsq_lags_builds_with_every_option():
    spec = LAG_SPEC
    F = n_outputs(spec)
    rng = np.random.default_rng(0)
    W1, b1 = rng.normal(size=(F, 16)), rng.normal(size=16)
    W2, b2 = rng.normal(size=(16, 8)), rng.normal(size=8)
    k0, n = make_predictor_v2(spec, W1, b1, W2, b2)
    for opts in OPTIONS:
        k1, n1 = make_predictor_v2(spec, W1, b1, W2, b2, **opts)
        assert n1 == n
        w0, w1 = np.zeros(n), np.zeros(n)
        for i, x in enumerate(odd_inputs()):
            assert k1(x, 1.0 + i % 2, w1) == k0(x, 1.0 + i % 2, w0)
