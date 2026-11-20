"""Submission contract of the root model.py, with the official Sample and a robustness battery.

Another candidate entrypoint runs the same battery with
``TSCLF_CONTRACT_MODEL=path/to/model.py TSCLF_CONTRACT_ARTIFACT=path/to/artifact``
(paths relative to the repository root; defaults: model.py and artifacts/current).
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from competition_api import ABSTAIN, N_CLASSES, Sample

from tsclf.modelio import load_model

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / os.environ.get("TSCLF_CONTRACT_MODEL", "model.py")
ARTIFACT = REPO / os.environ.get("TSCLF_CONTRACT_ARTIFACT", "artifacts/current")
META = {"sample_rate": 1.0, "group": "A", "level": 0.5}
# scipy is not listed: numba itself imports it when it is installed (it is preinstalled in Colab).
# tsclf.models is training-only code (parallel numba, MiniRocket): never on the inference path.
FORBIDDEN = ("sklearn", "pandas", "lightgbm", "torch", "wandb", "matplotlib", "tsclf.models")


@pytest.fixture(scope="module")
def model():
    cwd = Path.cwd()
    try:
        t0 = time.perf_counter()
        m = load_model(MODEL)
        m.setup_s = time.perf_counter() - t0
    finally:
        os.chdir(cwd)
    return m


def series(fill=None, seed=0, shape=(4, 256)):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=shape).astype(np.float32)
    if fill is not None:
        x[...] = fill
    return x


def partial_nan():
    x = series()
    x[0, 10:200] = np.nan
    x[2, ::3] = np.nan
    return x


def mixed_nonfinite():
    x = series()
    x[0, :5], x[1, :5], x[2, :5] = np.nan, np.inf, -np.inf
    return x


SERIES_CASES = {
    "normal": lambda: series(),
    "all_nan": lambda: series(np.nan),
    "partial_nan": partial_nan,
    "pos_inf": lambda: series(np.inf),
    "neg_inf": lambda: series(-np.inf),
    "mixed_nonfinite": mixed_nonfinite,
    "constant_zero": lambda: series(0.0),
    "constant_1e6": lambda: series(1e6),
    "huge_values": lambda: series() * np.float32(1e6),
    "tiny_values": lambda: series() * np.float32(1e-30),
}

META_CASES = {
    "empty": {},
    "unknown_group": {**META, "group": "Z"},
    "unseen_sample_rate": {**META, "sample_rate": 3.7},
    "nan_level": {**META, "level": float("nan")},
    "huge_level": {**META, "level": 1e12},
    "string_level": {**META, "level": "high"},
    "int_values": {"sample_rate": 2, "group": "B", "level": 3},
    "extra_key": {**META, "unexpected": "x"},
}


def assert_valid(y):
    assert type(y) is int, f"predict returned {type(y).__name__}, not a native int"
    assert y == ABSTAIN or 0 <= y < N_CLASSES


@pytest.mark.fast
def test_model_file_at_repo_root_and_setup_fast(model):
    assert MODEL.exists()
    assert model.setup_s < 30, f"setup took {model.setup_s:.1f} s"


@pytest.mark.fast
@pytest.mark.robustness
@pytest.mark.parametrize("case", sorted(SERIES_CASES))
def test_predict_series_battery(model, case):
    x = Sample(SERIES_CASES[case](), META)
    assert not x.series.flags.writeable
    assert_valid(model.predict(x))


@pytest.mark.fast
@pytest.mark.robustness
@pytest.mark.parametrize("case", sorted(META_CASES))
def test_predict_meta_battery(model, case):
    assert_valid(model.predict(Sample(series(), META_CASES[case])))


@pytest.mark.fast
@pytest.mark.robustness
@pytest.mark.parametrize("shape", [(4, 128), (3, 256), (4, 512)])
def test_predict_unexpected_shape_never_raises(model, shape):
    assert_valid(model.predict(Sample(series(shape=shape), META)))


@pytest.mark.fast
def test_predict_does_not_modify_input(model):
    x = Sample(partial_nan(), META)
    before = x.series.copy()
    model.predict(x)
    np.testing.assert_array_equal(x.series, before)


@pytest.mark.fast
def test_predict_is_fast_after_warmup(model):
    x = Sample(series(), META)
    for _ in range(100):
        model.predict(x)
    t0 = time.perf_counter_ns()
    for _ in range(1000):
        model.predict(x)
    mean_us = (time.perf_counter_ns() - t0) / 1000 / 1e3
    assert mean_us < 1000, f"mean predict latency {mean_us:.1f} us"


@pytest.mark.fast
@pytest.mark.robustness
def test_model_works_without_numba():
    """If numba is missing in the evaluation env, Model() must still build and predict."""
    code = (
        "import sys, runpy; sys.modules['numba'] = None; sys.path.insert(0, sys.argv[1])\n"
        "sys.path.insert(0, sys.argv[1] + '/contest')\n"
        "import numpy as np; from competition_api import Sample\n"
        "m = runpy.run_path(sys.argv[2])['Model']()\n"
        "from tsclf.inference.runtime import HAVE_NUMBA; assert not HAVE_NUMBA\n"
        "y = m.predict(Sample(np.full((4, 256), np.nan, np.float32), {}))\n"
        "assert type(y) is int; print('ok')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(REPO), str(MODEL)], capture_output=True, text=True
    )
    assert out.stdout.strip() == "ok", out.stderr[-2000:]


@pytest.mark.fast
def test_inference_path_imports_no_training_libraries():
    code = (
        "import sys, runpy; sys.path.insert(0, sys.argv[1]); "
        "ns = runpy.run_path(sys.argv[2]); ns['Model']()\n"
        f"bad = sorted(m for m in {FORBIDDEN!r} if m in sys.modules); print(','.join(bad))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(REPO), str(MODEL)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "", f"inference path imported: {out.stdout.strip()}"


@pytest.mark.fast
def test_no_numba_compilation_after_setup(model):
    """Harness-like inputs must hit the signatures warmed up in ``Model()``: a new one costs
    ~0.7 s on the first call, which the harness counts as a timeout."""
    n_before = len(model._kernel.signatures)
    raw = series(seed=3).tobytes()
    like_harness = np.frombuffer(raw, dtype=np.float32).reshape(4, 256)  # read-only, C order
    assert not like_harness.flags.writeable
    for meta in (META, {"sample_rate": 2, "group": "B", "level": -1}, {}, {"sample_rate": "x"}):
        assert_valid(model.predict(Sample(like_harness, meta)))
    assert_valid(model.predict(Sample(series(), META)))  # writable
    assert_valid(model.predict(Sample(series(shape=(4, 128)), META)))
    assert_valid(model.predict(Sample(series().astype(np.float64), META)))
    assert len(model._kernel.signatures) == n_before == 2


@pytest.mark.fast
def test_delivered_weights_are_exact_in_float32():
    """model.py stores W1/W2 as float32: decisions equal the float64 ones only if the cast is
    lossless. A retrained artifact that breaks this must be re-evaluated (quality may move)."""
    w = np.load(ARTIFACT / "weights.npz")
    for name in ("W1", "W2"):
        a = np.asarray(w[name], dtype=np.float64)
        assert np.array_equal(a.astype(np.float32).astype(np.float64), a), (
            f"{name} is not exact in float32: re-run the parity check of model.py against "
            "make_predictor(..., float32_weights=False) and re-evaluate before delivering"
        )
