"""The distilled model B5 (20261112-alt-distill-ens) runs exactly V7e's kernel with other weights.

Same feature specification (and hash), same kernel_options, same weight shapes and dtypes as V7e
(``artifacts/v2_v7e``): the generated kernel source is identical and only constant values change,
so no Colab latency A/B is needed (prereg). B5 is the delivered model (``artifacts/current``).
Also checks that the exported folded weights give the same decisions through the kernel as
through numpy (``W1``, ``b1``, ``W2``, ``b2`` round trip).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tsclf.features.v2 import generate_source, normalize_spec
from tsclf.inference.load import build_kernel
from tsclf.inference.runtime import synthetic_samples

REPO = Path(__file__).resolve().parents[1]
V7E = REPO / "artifacts" / "v2_v7e"
CANDS = [REPO / "artifacts" / "current"]

pytestmark = pytest.mark.fast
PARAM = pytest.mark.parametrize(
    "cand",
    [pytest.param(c, id=c.name) for c in CANDS if (c / "weights.npz").exists()],
)


def _load(art: Path):
    return json.loads((art / "config.json").read_text(encoding="utf-8")), np.load(
        art / "weights.npz"
    )


def _options(config: dict) -> dict:
    """Kernel options without ``fast_repair``: a bit-identical cleaning variant
    (``tests/test_fast_repair.py``) that the delivered artifact adds since 20261112-fast-repair."""
    return {k: v for k, v in config["kernel_options"].items() if k != "fast_repair"}


@PARAM
def test_same_spec_options_and_shapes_as_delivered(cand):
    c0, w0 = _load(V7E)
    c1, w1 = _load(cand)
    assert c1["features"] == c0["features"] and c1["features_hash"] == c0["features_hash"]
    assert _options(c1) == _options(c0)
    assert c1["hidden"] == c0["hidden"] and c1["n_features"] == c0["n_features"]
    for k in ("W1", "b1", "W2", "b2"):
        assert w1[k].shape == w0[k].shape and w1[k].dtype == w0[k].dtype, k
    spec = normalize_spec(c0["features"])
    assert generate_source(spec, **_options(c0)) == generate_source(
        normalize_spec(c1["features"]), **_options(c1)
    )
    assert not np.array_equal(w1["W1"], w0["W1"])  # really a different model


@PARAM
def test_kernel_decisions_match_numpy_logits(cand):
    from tsclf.features.v2 import features_batch

    c1, w1 = _load(cand)
    kernel, work = build_kernel(c1, w1)
    xs = [x for x in synthetic_samples()]
    rng = np.random.default_rng(3)
    xs += [rng.standard_normal((4, 256)).astype(np.float32) for _ in range(20)]
    spec = normalize_spec(c1["features"])
    for i, x in enumerate(xs):
        sr = 1.0 + i % 2
        pred = kernel(x, sr, work)
        X = features_batch(x[None], np.array([sr]), spec, **c1["kernel_options"])
        h = np.maximum(X @ w1["W1"].astype(np.float64) + w1["b1"], 0.0)
        z = h @ w1["W2"].astype(np.float64) + w1["b2"]
        top2 = np.sort(z[0])[-2:]
        if top2[1] - top2[0] > 1e-6:  # skip exact near-ties (float32 kernel vs float64 numpy)
            assert pred == int(np.argmax(z[0])), i
