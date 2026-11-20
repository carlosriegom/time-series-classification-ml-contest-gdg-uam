"""Virtual channel ``s01`` and the ``volwin`` / ``env`` ops (experiment 20261111-v6-source).

The numpy reference below is copied from docs/research/20261111-signal-hunt.md §6
(``source``, ``acfsq_sum``, ``trev_sum``, ``_envelope_sq``, ``env_phase_plane``, ``volwin_sum``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from test_v2 import clean_inputs, odd_inputs, smooth, z_of

from tsclf.features.v2 import (
    AUX_SHAPE,
    LENGTH,
    SpecError,
    buf_rows,
    features_batch,
    generate_source,
    make_features,
    make_predictor_v2,
    n_outputs,
    normalize_spec,
    spec_hash,
)

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[1]
L = LENGTH
TINY = 1e-12
ACFSQ_LAGS = (1, 2, 4, 8, 16, 32, 64)
TREV_LAGS = (1, 2, 3, 8)
SPEC = (
    [{"op": "corr", "pairs": [[0, 1], [1, 2], ["s01", 0]]}]
    + [{"op": "acfsq", "ch": ["s01"], "lag": k} for k in ACFSQ_LAGS]
    + [{"op": "trev", "ch": ["s01"], "lag": k} for k in TREV_LAGS]
    + [
        {"op": "volwin", "ch": ["s01", 2]},
        {"op": "env", "ch": ["s01", 3]},
        {"op": "moments", "ch": ["s01"]},
        {"op": "acf", "ch": ["s01"], "lags": [1, 5]},
        {"op": "sample_rate"},
    ]
)

# ----------------------------------------------------------------------------- research reference


def source(z0, z1):
    s = z0 + z1
    s = s - s.mean()
    sd = np.sqrt((s * s).mean())
    return s / sd if sd > TINY else np.zeros_like(s)


def acfsq_sum(z0, z1, lags):
    s = source(z0, z1)
    q = s * s - 1.0
    den = L * max((s**4).mean() - 1.0, TINY)
    return [float((q[: L - k] * q[k:]).sum() / den) for k in lags]


def trev_sum(z0, z1, lags):
    s = source(z0, z1)
    out = []
    for k in lags:
        d = s[k:] - s[:-k]
        out.append(float((d**3).mean() / max((d**2).mean(), TINY) ** 1.5))
    return out


def envelope_sq(s, w=3):
    m = np.convolve(s, np.ones(w) / w, mode="valid")
    u, v = m[1:-1], m[2:] - m[:-2]
    u = (u - u.mean()) / max(u.std(), TINY)
    v = (v - v.mean()) / max(v.std(), TINY)
    return u * u + v * v


def env_phase_plane(s):
    R = envelope_sq(s)
    mr = max(R.mean(), TINY)
    return [float(np.sqrt(R).mean() / np.sqrt(mr)), float(R.std() / mr)]


def volwin(s, ws=(8, 16, 32)):
    out = []
    for w in ws:
        e = (s[: len(s) // w * w].reshape(-1, w) ** 2).mean(-1)
        out.append(float(e.std() / max(e.mean(), TINY)))
    out.append(float(np.log((e.max() + 1e-3) / (e.min() + 1e-3))))
    return out


def reference(x, sr=2.0):
    """SPEC in numpy (s01 from the research ``source``)."""
    z, _ = z_of(x)
    s = source(z[0], z[1])
    out = [np.mean(z[0] * z[1]), np.mean(z[1] * z[2]), np.mean(s * z[0])]
    out += acfsq_sum(z[0], z[1], ACFSQ_LAGS)
    out += trev_sum(z[0], z[1], TREV_LAGS)
    out += volwin(s) + volwin(z[2])
    out += env_phase_plane(s) + env_phase_plane(z[3])
    out += [np.mean(s**3), np.mean(s**4) - 3.0]
    out += [np.sum(s[:-k] * s[k:]) / L for k in (1, 5)]
    out.append(sr)
    return np.array(out)


def run(spec, x, sr=2.0, **opts):
    fn, n = make_features(spec, **opts)
    buf = np.empty((buf_rows(spec), L))
    dz, out = np.empty(AUX_SHAPE), np.full(n, -99.0)
    fn(np.asarray(x, dtype=np.float32), sr, buf, dz, out)
    return out


# ----------------------------------------------------------------------------- tests


def test_spec_syntax():
    assert n_outputs(SPEC) == len(reference(clean_inputs()[0]))
    assert buf_rows(SPEC) == 5 and buf_rows([{"op": "acfsq", "ch": [0], "lag": 2}]) == 4
    assert normalize_spec([{"op": "trev", "ch": ["s01"], "lag": 1}])[0]["ch"] == ["s01"]
    assert spec_hash(SPEC) == spec_hash(json.loads(json.dumps(SPEC)))
    for bad in (
        [{"op": "rel_logstd", "ch": ["s01"]}],
        [{"op": "rel_logstd", "ch": [0], "ref_ch": ["s01"]}],
        [{"op": "dacf", "ch": ["s01"], "lags": [1]}],
        [{"op": "dcorr", "pairs": [["s01", 0]]}],
        [{"op": "acfsq", "ch": ["s02"], "lag": 1}],
        [{"op": "acfsq", "ch": [4], "lag": 1}],
        [{"op": "volwin", "ch": [0], "w": 8}],
    ):
        with pytest.raises(SpecError):
            normalize_spec(bad)


def test_s01_ops_match_the_research_reference():
    """features_batch (the generated kernel) vs the numpy reference of the research note."""
    xs = clean_inputs() + [smooth(40 + s, scale=0.2 + 0.3 * s) for s in range(10)]
    X = np.stack(xs)
    F = features_batch(X, np.full(len(X), 2.0), SPEC)
    for x, f in zip(xs, F, strict=True):
        np.testing.assert_allclose(f, reference(x), rtol=1e-10, atol=1e-10)


@pytest.mark.robustness
@pytest.mark.parametrize(
    "opts",
    [
        {},
        pytest.param({"fast_fill": True}, marks=pytest.mark.slow),
        pytest.param({"fuse_lags": True}, marks=pytest.mark.slow),
        {"fast_fill": True, "fuse_lags": True},
    ],
)
def test_odd_inputs_are_finite_and_options_agree(opts):
    with np.errstate(all="ignore"):
        for i, x in enumerate(odd_inputs()):
            got = run(SPEC, x, 1.0 + i % 2, **opts)
            assert np.isfinite(got).all() and (got != -99.0).all()
            if opts:
                np.testing.assert_allclose(got, run(SPEC, x, 1.0 + i % 2), rtol=1e-12, atol=1e-12)


def test_fuse_lags_covers_s01():
    src = generate_source(SPEC, fuse_lags=True)[0]
    assert src.count("zr[t] = buf[4, t] * buf[4, t] - 1.0") == 1  # 7 acfsq lags, one loop
    assert "c01 += a * b" in src and "out[0] = c01 / L" in src  # corr(0, 1) fused with s01


@pytest.mark.parametrize(
    "name",
    [
        "spec",
        pytest.param("v7e", marks=pytest.mark.slow),
    ],
)
def test_predictor_matches_features_batch_and_never_compiles_again(name):
    """Predictor == numpy MLP on features_batch (SPEC and the delivered V7e specification);
    read-only and writable inputs only hit the two warmed signatures."""
    if name == "spec":
        spec = SPEC
    else:
        spec = json.loads((REPO / "configs" / "features_v2_v7e.json").read_text())
    F = n_outputs(spec)
    rng = np.random.default_rng(0)
    W1, b1 = rng.normal(size=(F, 64)) * 0.3, rng.normal(size=64)
    W2, b2 = rng.normal(size=(64, 8)), rng.normal(size=8)
    W1, W2 = W1.astype(np.float32).astype(np.float64), W2.astype(np.float32).astype(np.float64)
    for opts in ({}, {"fast_fill": True, "fuse_lags": True}):
        k, size = make_predictor_v2(spec, W1, b1, W2, b2, **opts)
        work = np.zeros(size)
        xs = odd_inputs()[:30]
        X = np.stack(xs)
        Fx = features_batch(X, np.full(len(X), 2.0), spec)
        for x, f in zip(xs, Fx, strict=True):
            ro = np.frombuffer(x.tobytes(), dtype=np.float32).reshape(x.shape)
            got = k(ro, 2.0, work)
            assert got == k(x.copy(), 2.0, work)
            scores = np.maximum(f @ W1 + b1, 0.0) @ W2 + b2
            np.testing.assert_allclose(work[-8:], scores, rtol=1e-9, atol=1e-9)
            assert got == int(np.argmax(scores))
        assert len(k.signatures) == 2


def test_a_four_row_buffer_is_rejected():
    fn, n = make_features(SPEC)
    with pytest.raises(ValueError):
        fn(smooth(1), 1.0, np.empty((4, L)), np.empty(AUX_SHAPE), np.empty(n))
