"""Op ``m3`` (experiment 20261112-m3-probe): off-diagonal third-order moments.

The numpy reference is the one proposed in docs/research/20261112-alt-signal-hunt-3.md §5
(``source``, ``m3``), generalised to any channel.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_v2 import clean_inputs, odd_inputs, smooth, z_of
from test_v2_c3 import c3, run, source

from tsclf.features.v2 import (
    LENGTH,
    SpecError,
    features_batch,
    generate_source,
    n_outputs,
    normalize_spec,
)

pytestmark = pytest.mark.fast

L = LENGTH
M3_ALL = [[1, 2], [1, 3], [2, 3], [1, 4], [2, 4], [3, 4], [2, 6], [3, 6], [4, 6], [4, 8], [2, 8],
          [6, 8], [8, 16], [4, 12]]  # fmt: skip
C3_LAGS = [-4, -2, -1, 1, 2, 4]
# m3 after its channel's c3 (the delivered layout), before it, on a channel without c3, on a
# channel whose c3 is in another op, and with a long lag. The pair (2, 130) on ch 3 does not fit
# in the padding (2 k > 248): the c3 op on [1, 3] falls back to plain loops while ch 1's c3 was
# already computed in the fused loop of the first m3 op (written twice, same value)
SPEC = [
    {"op": "m3", "ch": [1], "pairs": [[1, 2], [5, 9]]},
    {"op": "c3", "ch": ["s01"], "lags": C3_LAGS},
    {"op": "m3", "ch": ["s01"], "pairs": M3_ALL},
    {"op": "m3", "ch": [2, 3], "pairs": [[3, 7]]},
    {"op": "c3", "ch": [1, 3], "lags": [2]},
    {"op": "m3", "ch": [0], "pairs": [[1, 100]]},
    {"op": "m3", "ch": [3], "pairs": [[2, 130]]},
    {"op": "sample_rate"},
]
FUSED = {"fast_fill": True, "fuse_lags": True, "chan_loops": True, "fuse_more": True}


def m3(s, pairs):
    """m3(j, k) = sum_{t=0}^{L-1-k} s_t s_{t+j} s_{t+k} / (L - k), 0 < j < k."""
    return [float((s[: L - k] * s[j : L - k + j] * s[k:]).sum() / (L - k)) for j, k in pairs]


def reference(x, sr=2.0):
    z, _ = z_of(x)
    s = source(z[0], z[1])
    out = m3(z[1], [[1, 2], [5, 9]]) + c3(s, C3_LAGS) + m3(s, M3_ALL)
    out += m3(z[2], [[3, 7]]) + m3(z[3], [[3, 7]]) + c3(z[1], [2]) + c3(z[3], [2])
    out += [*m3(z[0], [[1, 100]]), *m3(z[3], [[2, 130]]), sr]
    return np.array(out)


def test_syntax():
    assert n_outputs(SPEC) == len(reference(clean_inputs()[0]))
    assert normalize_spec([{"op": "m3", "ch": ["s01"], "pairs": [(1, 2)]}])[0]["pairs"] == [[1, 2]]
    for bad in (
        [{"op": "m3", "ch": [0], "pairs": [[0, 2]]}],
        [{"op": "m3", "ch": [0], "pairs": [[2, 2]]}],
        [{"op": "m3", "ch": [0], "pairs": [[3, 2]]}],
        [{"op": "m3", "ch": [0], "pairs": [[1, L - 1]]}],
        [{"op": "m3", "ch": [0], "pairs": [[1, 2, 3]]}],
        [{"op": "m3", "ch": [0], "pairs": [[1.0, 2]]}],
        [{"op": "m3", "ch": [0], "pairs": 3}],
        [{"op": "m3", "ch": ["s02"], "pairs": [[1, 2]]}],
    ):
        with pytest.raises(SpecError):
            normalize_spec(bad)


@pytest.mark.parametrize("opts", [{}, FUSED])
def test_op_matches_the_research_reference(opts):
    """The generated kernel (plain loops and fused into the c3 loop) vs the numpy reference."""
    xs = clean_inputs() + [smooth(70 + s, scale=0.2 + 0.3 * s) for s in range(10)]
    F = features_batch(np.stack(xs), np.full(len(xs), 2.0), SPEC, **opts)
    for x, f in zip(xs, F, strict=True):
        np.testing.assert_allclose(f, reference(x), rtol=1e-10, atol=1e-10)


def test_fused_pairs_ride_in_the_c3_loop():
    """With fuse_more the s01 pairs add accumulators to the existing c3 loop: no new loop."""
    base = [{"op": "c3", "ch": ["s01"], "lags": C3_LAGS}]
    both = [*base, {"op": "m3", "ch": ["s01"], "pairs": M3_ALL}]
    s0, _ = generate_source(normalize_spec(base), **FUSED)
    s1, _ = generate_source(normalize_spec(both), **FUSED)
    assert s1.count("for t in range") == s0.count("for t in range")
    assert s1.count("w3_") == 3 * len(M3_ALL)


@pytest.mark.robustness
@pytest.mark.parametrize("opts", [{}, FUSED])
def test_odd_inputs_are_finite_and_options_agree(opts):
    with np.errstate(all="ignore"):
        for i, x in enumerate(odd_inputs()):
            got = run(SPEC, x, 1.0 + i % 2, **opts)
            assert np.isfinite(got).all() and (got != -99.0).all()
            if opts:
                np.testing.assert_allclose(got, run(SPEC, x, 1.0 + i % 2), rtol=1e-12, atol=1e-12)
