"""Ops ``c3`` and ``envacf`` (experiment 20261111-v7-c3).

The numpy reference is copied from docs/research/20261111-signal-hunt-2.md §6 (``source``, ``c3``,
``envacf``; branch exp/20261111-signal-hunt-2) and generalised to any channel.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_v2 import clean_inputs, odd_inputs, smooth, z_of

from tsclf.features.v2 import (
    AUX_SHAPE,
    LENGTH,
    SpecError,
    buf_rows,
    features_batch,
    make_features,
    n_outputs,
    normalize_spec,
)

pytestmark = pytest.mark.fast

L = LENGTH
TINY = 1e-12
C3_LAGS = [-4, -2, -1, 1, 2, 4]
ENV_LAGS = [2, 4, 8, 16, 32, 64]
# envacf right after env (R reused across trev / c3), after volwin (R recomputed), and alone
SPEC = [
    {"op": "env", "ch": ["s01"]},
    {"op": "trev", "ch": ["s01"], "lag": 1},
    {"op": "c3", "ch": ["s01"], "lags": C3_LAGS},
    {"op": "envacf", "ch": ["s01"], "lags": ENV_LAGS},
    {"op": "volwin", "ch": ["s01"]},
    {"op": "envacf", "ch": ["s01"], "lags": [1, 3]},
    {"op": "c3", "ch": [2], "lags": [-8, 5]},
    {"op": "envacf", "ch": [3], "lags": [2, 251]},
    {"op": "sample_rate"},
]


def source(z0, z1):
    s = z0 + z1
    s = s - s.mean()
    sd = np.sqrt((s * s).mean())
    return s / sd if sd > TINY else np.zeros_like(s)


def c3(s, lags):
    out = []
    for k in lags:
        a = s[max(0, -k) : L - max(0, k)]
        b = s[max(0, k) : L - max(0, -k)]
        out.append(float((a * a * b).mean()))
    return out


def envacf(s, lags, w=3):
    m = np.convolve(s, np.ones(w) / w, mode="valid")
    u, v = m[1:-1], m[2:] - m[:-2]
    u = (u - u.mean()) / max(u.std(), TINY)
    v = (v - v.mean()) / max(v.std(), TINY)
    r = u * u + v * v
    r = r - r.mean()
    den = max((r * r).sum(), TINY)
    return [float((r[:-k] * r[k:]).sum() / den) for k in lags]


def env_outputs(s, w=3):
    m = np.convolve(s, np.ones(w) / w, mode="valid")
    u, v = m[1:-1], m[2:] - m[:-2]
    u = (u - u.mean()) / max(u.std(), TINY)
    v = (v - v.mean()) / max(v.std(), TINY)
    r = u * u + v * v
    mr = max(r.mean(), TINY)
    return [float(np.sqrt(r).mean() / np.sqrt(mr)), float(r.std() / mr)]


def volwin(s, ws=(8, 16, 32)):
    out = []
    for w in ws:
        e = (s[: len(s) // w * w].reshape(-1, w) ** 2).mean(-1)
        out.append(float(e.std() / max(e.mean(), TINY)))
    out.append(float(np.log((e.max() + 1e-3) / (e.min() + 1e-3))))
    return out


def reference(x, sr=2.0):
    z, _ = z_of(x)
    s = source(z[0], z[1])
    d = s[1:] - s[:-1]
    out = [*env_outputs(s), float((d**3).mean() / max((d**2).mean(), TINY) ** 1.5)]
    out += c3(s, C3_LAGS) + envacf(s, ENV_LAGS) + volwin(s) + envacf(s, [1, 3])
    out += c3(z[2], [-8, 5]) + envacf(z[3], [2, 251]) + [sr]
    return np.array(out)


def run(spec, x, sr=2.0, **opts):
    fn, n = make_features(spec, **opts)
    buf, dz, out = np.empty((buf_rows(spec), L)), np.empty(AUX_SHAPE), np.full(n, -99.0)
    fn(np.asarray(x, dtype=np.float32), sr, buf, dz, out)
    return out


def test_syntax():
    assert n_outputs(SPEC) == len(reference(clean_inputs()[0]))
    assert normalize_spec([{"op": "c3", "ch": ["s01"], "lags": [-3, 3]}])[0]["lags"] == [-3, 3]
    for bad in (
        [{"op": "c3", "ch": [0], "lags": [0]}],
        [{"op": "c3", "ch": [0], "lags": [L - 1]}],
        [{"op": "c3", "ch": [0], "lags": 2}],
        [{"op": "envacf", "ch": [0], "lags": [0]}],
        [{"op": "envacf", "ch": [0], "lags": [L - 4]}],
        [{"op": "envacf", "ch": ["s02"], "lags": [2]}],
    ):
        with pytest.raises(SpecError):
            normalize_spec(bad)


def test_ops_match_the_research_reference():
    """features_batch (the generated kernel) vs the numpy reference of the research note."""
    xs = clean_inputs() + [smooth(70 + s, scale=0.2 + 0.3 * s) for s in range(10)]
    X = np.stack(xs)
    F = features_batch(X, np.full(len(X), 2.0), SPEC)
    for x, f in zip(xs, F, strict=True):
        np.testing.assert_allclose(f, reference(x), rtol=1e-10, atol=1e-10)


@pytest.mark.robustness
@pytest.mark.parametrize("opts", [{}, {"fast_fill": True, "fuse_lags": True}])
def test_odd_inputs_are_finite_and_options_agree(opts):
    with np.errstate(all="ignore"):
        for i, x in enumerate(odd_inputs()):
            got = run(SPEC, x, 1.0 + i % 2, **opts)
            assert np.isfinite(got).all() and (got != -99.0).all()
            if opts:
                np.testing.assert_allclose(got, run(SPEC, x, 1.0 + i % 2), rtol=1e-12, atol=1e-12)


KEEPERS = [
    {"op": "rel_logstd", "ch": [0], "ref_ch": [0, 1]},
    {"op": "moments", "ch": ["s01"]},
    {"op": "zcr", "ch": ["s01"]},
    {"op": "ddstd", "ch": ["s01"]},
    {"op": "diffmom", "ch": ["s01"]},
    {"op": "trev", "ch": ["s01"], "lag": 2},
    {"op": "corr", "pairs": [[0, 1]]},
    {"op": "dcorr", "pairs": [[0, 2]]},
    {"op": "dacf", "ch": [1], "lags": [1, 3]},
    {"op": "c3", "ch": ["s01"], "lags": [-2, 3]},
]


@pytest.mark.parametrize(
    "opts", [{}, {"fast_fill": True, "fuse_lags": True, "chan_loops": True, "fuse_more": True}]
)
def test_ops_that_keep_the_envelope_row_really_keep_it(opts):
    """envacf reuses env's R across the ops of ``_KEEPS_ENV_ROW`` (all of them in a row here):
    compare with the path where a volwin before envacf forces the recomputation. Guards the list
    if an op starts writing dz[N_CH] (with fuse_more, c3 does and must invalidate the reuse)."""
    from tsclf.features.v2 import _KEEPS_ENV_ROW

    assert {p["op"] for p in KEEPERS} == set(_KEEPS_ENV_ROW)
    env, acf = {"op": "env", "ch": ["s01"]}, {"op": "envacf", "ch": ["s01"], "lags": ENV_LAGS}
    reuse = [env, *KEEPERS, acf]
    recompute = [env, *KEEPERS, {"op": "volwin", "ch": ["s01"]}, acf]
    n = len(ENV_LAGS)
    for x in clean_inputs()[:4]:
        got, want = run(reuse, x, **opts)[-n:], run(recompute, x, **opts)[-n:]
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
