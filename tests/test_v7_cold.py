"""Code-size options of the v2 generator (experiment 20261111-v7-cold): ``chan_loops`` (per-channel
passes in one runtime channel loop) and ``fuse_more`` (trev / c3 / envacf lags fused). Same
decisions as the compact kernel; the generated code of the default options is pinned."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from test_v2 import ALL_OPS, odd_inputs, smooth

from tsclf.features.v2 import AUX_SHAPE, LENGTH, buf_rows, generate_source, make_features

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[1]
L = LENGTH
BASE = {"fast_fill": True, "fuse_lags": True}
# sha256 of generate_source without the code-size options (compact = fast_fill + fuse_lags or
# nothing): V7e's specification (the delivered one, artifacts/v2_v7e) and SPEC below
PINNED = {
    ("v7e", False): "2a815de1ff0be16f748dc64d61cbe363388d71d697173dd824c085816fa296aa",
    ("v7e", True): "59fb5505bb13e7ccc81f726f3561448bdb53f9a9b58ce97778b47aaeacd426a3",
    ("spec", False): "05f61f85fb1751f4ddc9183805ec7e0315fc5592205704664c6543d7ea543576",
    ("spec", True): "8f5052f8e3e336a79cf321710178f0354715516b95892c12e7a80f43c6ebe5c5",
}
# channels sharing every per-channel pass, plus s01 with fused trev / c3 / envacf lags; one
# channel group that is not contiguous (1, 3) and a c3 lag beyond the padding
SPEC = [
    {"op": "rel_logstd", "ch": [0, 1, 2, 3], "ref_ch": [0, 1, 2, 3]},
    {"op": "moments", "ch": [0, 1, 3]},
    {"op": "acf", "ch": [1, 3], "lags": [1, 2, 7, 32]},
    {"op": "zcr", "ch": [0, 1, 3]},
    {"op": "ddstd", "ch": [0, 1, 3]},
    {"op": "diffmom", "ch": [0, 1]},
    {"op": "trev", "ch": [0, 1, "s01"], "lag": 3},
    {"op": "acfsq", "ch": [0, 1], "lag": 8},
    {"op": "corr", "pairs": [[0, 1], [0, 2]]},
    {"op": "acfsq", "ch": ["s01"], "lag": 2},
    {"op": "env", "ch": ["s01"]},
    {"op": "trev", "ch": ["s01"], "lag": 1},
    {"op": "envacf", "ch": ["s01"], "lags": [2, 8, 64]},
    {"op": "c3", "ch": ["s01", 2], "lags": [-4, -1, 1, 4]},
    {"op": "c3", "ch": [3], "lags": [200]},
    {"op": "sample_rate"},
]
OPTS = [{"chan_loops": True}, {"fuse_more": True}, {"chan_loops": True, "fuse_more": True}]


def run(spec, x, sr=2.0, **opts):
    fn, n = make_features(spec, **opts)
    buf = np.empty((buf_rows(spec), L))
    out = np.full(n, -99.0)
    fn(np.asarray(x, dtype=np.float32), sr, buf, np.empty(AUX_SHAPE), out)
    return out


def test_defaults_generate_the_pinned_code():
    v7e = json.loads((REPO / "artifacts" / "v2_v7e" / "config.json").read_text())["features"]
    for (name, compact), digest in PINNED.items():
        spec = v7e if name == "v7e" else SPEC
        opts = BASE if compact else {}
        src = generate_source(spec, **opts)[0]
        assert hashlib.sha256(src.encode()).hexdigest() == digest, (name, compact)


def test_options_shape_the_generated_code():
    src = generate_source(SPEC, **BASE, chan_loops=True, fuse_more=True)[0]
    assert "for ci_ in range(min(series.shape[0] - 1, 3)):" in src  # moments/zcr/ddstd 0, 1, 3
    assert "ch_ = (1, 3,)[ci_]" in src  # acf on the non-contiguous pair
    assert src.count("h2_") >= 2 and "for t in range(3, L):" in src  # trev s01 lags 1 and 3
    assert "for t in range(0, L - 200):" in src  # c3 lag 200 > padding: per-lag loop


@pytest.mark.parametrize(
    "spec, opts",
    [
        pytest.param(sp, o, id=f"{sn}-{on}", marks=[] if fast else [pytest.mark.slow])
        for sn, sp in (("all_ops", ALL_OPS), ("spec", SPEC))
        for on, o in zip(("chan", "more", "chan_more"), OPTS, strict=True)
        for fast in [(sn, on) in (("all_ops", "chan"), ("spec", "chan_more"))]
    ],
)
def test_options_match_the_compact_kernel(spec, opts):
    with np.errstate(all="ignore"):
        for i, x in enumerate(odd_inputs()):
            base = run(spec, x, 1.0 + i % 2, **BASE)
            got = run(spec, x, 1.0 + i % 2, **BASE, **opts)
            assert np.isfinite(got).all() and (got != -99.0).all()
            if opts == {"chan_loops": True}:
                np.testing.assert_array_equal(got, base)  # same arithmetic, other loop
            else:
                np.testing.assert_allclose(got, base, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_delivered_kernel_decides_like_its_compact_version():
    """``artifacts/current`` with and without ``chan_loops`` / ``fuse_more``: same decisions,
    logits equal to 1e-12, and no numba signature compiled by ``predict`` after the warm-up."""
    from types import SimpleNamespace

    from tsclf.inference.load import build_kernel
    from tsclf.modelio import load_model

    art = REPO / "artifacts" / "current"
    config = json.loads((art / "config.json").read_text(encoding="utf-8"))
    assert config["kernel_options"]["chan_loops"] and config["kernel_options"]["fuse_more"]
    ref, ref_work = build_kernel(
        config, np.load(art / "weights.npz"), chan_loops=False, fuse_more=False
    )
    cwd = Path.cwd()
    try:
        model = load_model(REPO / "model.py")
    finally:
        os.chdir(cwd)
    n_before = len(model._kernel.signatures)
    for i, x in enumerate([*odd_inputs(), *(smooth(70 + s) for s in range(30))]):
        ro = np.frombuffer(x.tobytes(), dtype=np.float32).reshape(x.shape)
        sr = 1.0 + i % 2
        y = model.predict(SimpleNamespace(series=ro, meta={"sample_rate": sr}))
        assert type(y) is int and y == ref(ro, sr, ref_work)
        np.testing.assert_allclose(model._work[-8:], ref_work[-8:], rtol=0, atol=1e-12)
    assert len(model._kernel.signatures) == n_before == 2
