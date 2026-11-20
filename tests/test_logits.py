"""Optional ``logits(x)`` contract: evaluation-side only (the harness never calls it)."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tsclf.evaluation import logits_dataset
from tsclf.modelio import load_model

pytestmark = pytest.mark.fast
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    cwd = Path.cwd()
    try:
        return load_model(REPO / "model.py")
    finally:
        os.chdir(cwd)


def _samples(n=300, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for j in range(n):
        x = (rng.standard_normal((4, 256)) * rng.uniform(0.1, 5, (4, 1))).astype(np.float32)
        if j % 7 == 0:
            x[j % 4, 20:90] = np.nan
        if j % 11 == 0:
            x[:] = np.nan
        x.setflags(write=False)
        out.append(SimpleNamespace(series=x, meta={"sample_rate": float(1 + j % 2)}))
    return out


def test_argmax_of_logits_is_predict_and_no_new_compilation(model):
    n_sig = len(model._kernel.signatures)
    for s in _samples():
        z = model.logits(s)
        assert z.shape == (8,) and np.isfinite(z).all()
        assert int(np.argmax(z)) == model.predict(s)
    assert len(model._kernel.signatures) == n_sig


def test_logits_dataset_optional_and_robust():
    ds = _samples(5)
    assert logits_dataset(SimpleNamespace(predict=lambda x: 0), ds) is None

    def flaky(x):
        if x.meta["sample_rate"] == 2.0:
            raise RuntimeError
        return np.arange(8.0)

    out = logits_dataset(SimpleNamespace(logits=flaky), ds)
    assert out.shape == (5, 8) and out.dtype == np.float32
    assert np.isnan(out[1]).all() and (out[0] == np.arange(8)).all()
    bad = logits_dataset(SimpleNamespace(logits=lambda x: np.zeros(3)), ds)
    assert np.isnan(bad).all()
