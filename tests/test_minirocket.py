"""MiniRocket (training-only diagnostic): numba transform vs numpy reference, invariances, ridge,
pairwise metrics."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tsclf.metrics.pairs import auc, best_balanced_acc, paired_auc_ci
from tsclf.models.minirocket import (
    GramRidge,
    cross_channel_corr,
    fit_biases,
    n_conv_features,
    preprocess,
    reference_transform,
    transform,
)

pytestmark = pytest.mark.fast


def _series(n=3, seed=0):
    return np.random.default_rng(seed).standard_normal((n, 4, 256)).astype(np.float32)


def test_transform_matches_reference():
    X, _ = preprocess(_series())
    b = fit_biases(X, seed=0)
    got = transform(X[:1, :1], b[:1])
    want = reference_transform(X[:1, :1], b[:1], kernels=[0, 1, 41, 83])
    assert got.shape == (1, n_conv_features(1))
    done = ~np.isnan(want)
    assert done.sum() == 4 * 10 * 2  # 4 kernels x 10 dilations x 2 biases, both paddings
    np.testing.assert_allclose(got[done], want[done], atol=1e-6)


def test_preprocess_invariant_to_offset_and_scale_and_handles_nan():
    s = _series(2)
    X, rel = preprocess(s)
    X2, rel2 = preprocess(s * 3 + 100)  # global scale + offset: nothing changes
    np.testing.assert_allclose(X, X2, atol=1e-3)
    np.testing.assert_allclose(rel, rel2, atol=1e-4)
    s[0, 1, 10:40] = np.nan
    s[1] = np.nan
    X3, rel3 = preprocess(s)
    assert np.isfinite(X3).all() and np.isfinite(rel3).all()


def test_cross_channel_corr():
    X = np.random.default_rng(2).standard_normal((5, 4, 256))
    X[:, 1] = 2 * X[:, 0] + 1  # ch0-ch1 perfectly correlated, levels and diffs
    C = cross_channel_corr(X)
    assert C.shape == (5, 12)
    np.testing.assert_allclose(C[:, 0], 1.0, atol=1e-9)
    np.testing.assert_allclose(C[:, 6], 1.0, atol=1e-9)
    want = np.corrcoef(X[0, 2], X[0, 3])[0, 1]
    np.testing.assert_allclose(C[0, 5], want, atol=1e-9)
    assert np.isfinite(cross_channel_corr(np.zeros((1, 4, 256)))).all()


def test_gram_ridge_matches_lstsq_and_subset():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((400, 6))
    Y = X @ rng.standard_normal((6, 2)) + 0.5
    r = GramRidge(6, 2)
    r.add(X[:150], Y[:150])
    r.add(X[150:], Y[150:])
    cols = np.array([0, 2, 5])
    sub = r.subset(cols)
    direct = GramRidge(3, 2)
    direct.add(X[:, cols], Y)
    W, b = r.solve(1e-9)
    np.testing.assert_allclose(X @ W + b, Y, atol=1e-4)
    Ws, bs = sub.solve(0.1)
    Wd, bd = direct.solve(0.1)
    np.testing.assert_allclose(Ws, Wd, atol=1e-10)
    np.testing.assert_allclose(bs, bd, atol=1e-10)


def test_pair_metrics():
    rng = np.random.default_rng(3)
    pos = rng.random(300) < 0.4
    score = np.round(rng.standard_normal(300) + pos, 1)  # rounded: many ties
    assert abs(auc(score, pos) - roc_auc_score(pos, score)) < 1e-12
    assert best_balanced_acc(np.where(pos, 1.0, 0.0), pos) == 1.0
    lo, hi = paired_auc_ci(score, score, pos, n_boot=50)
    assert lo == hi == 0.0
