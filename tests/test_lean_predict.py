"""Experiment 20261112-lean-predict: shape guard inside the kernel, no Python checks in ``predict``.

The guarded kernel must decide (and leave the logits) exactly like the delivered one on valid
inputs, return ABSTAIN for a wrong shape, and ``model.py`` must never compile a new numba
signature after its setup, whatever it is given.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from competition_api import ABSTAIN, N_CLASSES, Sample
from test_fast_repair import edge_inputs
from test_v2 import clean_inputs, odd_inputs

from tsclf.inference.load import build_kernel
from tsclf.modelio import load_model

pytestmark = pytest.mark.fast

REPO = Path(__file__).resolve().parents[1]
CUR = REPO / "artifacts" / "current"
INPUTS = clean_inputs() + odd_inputs() + edge_inputs()[:40]


def _kernels():
    config = json.loads((CUR / "config.json").read_text(encoding="utf-8"))
    w = np.load(CUR / "weights.npz")
    return build_kernel(config, w), build_kernel(config, w, shape_guard=True)


def test_guarded_kernel_equals_the_delivered_one_on_valid_inputs():
    (k0, w0), (k1, w1) = _kernels()
    with np.errstate(all="ignore"):
        for x in INPUTS:
            for arr in (x, np.frombuffer(x.tobytes(), dtype=np.float32).reshape(x.shape)):
                for sr in (1.0, 2.0, np.nan):
                    assert k0(arr, sr, w0) == k1(arr, sr, w1)
                    assert np.array_equal(w0[-N_CLASSES:], w1[-N_CLASSES:])


def test_guarded_kernel_abstains_on_a_wrong_shape():
    _, (k1, w1) = _kernels()
    for shape in ((4, 128), (3, 256), (4, 255), (1, 1)):
        assert k1(np.zeros(shape, np.float32), 1.0, w1) == ABSTAIN


def test_model_never_compiles_after_setup():
    cwd = Path.cwd()
    try:
        model = load_model(REPO / "model.py")
    finally:
        os.chdir(cwd)
    n = len(model._kernel.signatures)
    rng = np.random.default_rng(0)
    odd = [
        np.ascontiguousarray(rng.normal(size=(256, 4)).astype(np.float32)).T,  # not C-contiguous
        rng.normal(size=(4, 256)).astype(np.float32)[:, ::2],  # strided
        rng.normal(size=(4, 128)).astype(np.float32),
        rng.normal(size=(4, 256)).astype(np.float32),
    ]
    for arr in odd:
        for meta in ({"sample_rate": 1.0}, {"sample_rate": 2}, {}, {"sample_rate": "x"}):
            y = model.predict(Sample(arr, meta))
            assert type(y) is int and (y == ABSTAIN or 0 <= y < N_CLASSES)
    assert len(model._kernel.signatures) == n
