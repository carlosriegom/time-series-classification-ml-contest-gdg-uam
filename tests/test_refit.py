"""Decision-bias refit of an exported artifact: calib split, exact refold, floor rescue."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from competition_api import Sample

from tsclf.data.splits import calib_split
from tsclf.decision.policy import fit_coordinate_ascent
from tsclf.decision.refit import fallback_class, per_class_recall, refold_bias, uniform_logits
from tsclf.features.v0 import meta_scalars
from tsclf.features.v1 import LENGTH, N_CH, N_FEATURES, compute_features
from tsclf.inference.mlp_v0 import reference_predict
from tsclf.metrics.score import LAM
from tsclf.modelio import load_model

pytestmark = pytest.mark.fast
K = 8
FLOOR = LAM / (1 + LAM)  # recall below which a class term sits at eps (no abstention)
REPO = Path(__file__).resolve().parents[1]
ARTIFACT = REPO / "artifacts" / "v1"  # the v1 model (delivered until 20261111-v2-economy)


def test_calib_split_matches_the_v0_training_recipe():
    train_idx = np.random.default_rng(5).permutation(100_000)[:79_994]
    fit, cal = calib_split(train_idx, seed=0)
    # recipe of the v0 training script when the v0/v1 artifacts were trained
    perm = np.random.default_rng(0).permutation(train_idx)
    n_cal = len(perm) // 10
    np.testing.assert_array_equal(cal, np.sort(perm[:n_cal]))
    np.testing.assert_array_equal(fit, np.sort(perm[n_cal:]))
    assert len(cal) == 7999 and not np.intersect1d(fit, cal).size
    np.testing.assert_array_equal(np.sort(np.r_[fit, cal]), np.sort(train_idx))


def test_refold_replaces_only_the_stored_biases():
    rng = np.random.default_rng(0)
    W1, b1 = rng.normal(size=(20, 16)), rng.normal(size=16)
    W2, raw_b2 = rng.normal(size=(16, K)), rng.normal(size=K)
    old, new = rng.normal(size=K), rng.normal(size=K)
    X = rng.normal(size=(300, 20))
    b2_old = raw_b2 + old  # what the export stores
    u = uniform_logits(X, W1, b1, W2, b2_old, old)
    np.testing.assert_allclose(u, np.maximum(X @ W1 + b1, 0) @ W2 + raw_b2, atol=1e-12)
    b2_new = refold_bias(b2_old, old, new)
    np.testing.assert_allclose(b2_new, raw_b2 + new, atol=1e-12)
    # the kernel's plain argmax on the refolded b2 is the policy "uniform logits + new biases"
    expected = (u + new).argmax(1)
    got = [reference_predict(x, W1, b1, W2, b2_new) for x in X]
    np.testing.assert_array_equal(got, expected)
    # refitting twice from the stored state does not drift
    np.testing.assert_allclose(refold_bias(b2_new, new, old), b2_old, atol=1e-12)


def inseparable_pair(n: int, seed: int):
    """Classes 6 and 7 share their evidence; a constant offset sends most of both to 7."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, size=n)
    z = rng.normal(size=(n, K))
    z[np.arange(n), y] += 3.0
    pair = y >= 6
    z[pair, 6] = z[pair, 7] = 3.0 + rng.normal(size=pair.sum())
    z[pair, 6] += rng.normal(scale=0.5, size=pair.sum()) - 0.6
    z[pair & (y == 6), 6] += 0.2  # weak genuine signal
    return z, y


def test_refit_lifts_a_floored_class_and_moves_the_fallback():
    z_fit, y_fit = inseparable_pair(20_000, seed=0)
    z_ev, y_ev = inseparable_pair(20_000, seed=1)
    before = per_class_recall(y_ev, z_ev.argmax(1))
    assert before[6] < FLOOR < before[7]
    assert fallback_class(y_ev, z_ev.argmax(1)) == 6
    policy = fit_coordinate_ascent(z_fit, y_fit, t_bar=42e-6)
    after = per_class_recall(y_ev, policy.predict(z_ev))
    assert after[6] > FLOOR and after[7] > FLOOR
    assert policy.log_bias[6] > policy.log_bias[7]
    np.testing.assert_allclose(after[:6], before[:6], atol=0.03)  # the other classes barely move


def test_delivered_model_is_the_numpy_policy_with_the_config_biases():
    config = json.loads((ARTIFACT / "config.json").read_text(encoding="utf-8"))
    w = np.load(ARTIFACT / "weights.npz")
    assert config["features"] == "v1" and w["W1"].shape[0] == N_FEATURES
    bias = np.asarray(config["decision_log_bias"])
    assert bias.shape == (K,) and np.isfinite(bias).all() and abs(bias.mean()) < 1e-3
    # fallback = weakest class on the calib set = largest W_k (no abstention)
    assert config["fallback_class"] == int(np.argmin(config["calib_shifted_a_k"]))
    cwd = Path.cwd()
    try:
        model = load_model(REPO / "baselines" / "v1_ref" / "model.py")
    finally:
        os.chdir(cwd)
    rng = np.random.default_rng(3)
    buf, feat = np.empty((N_CH, LENGTH)), np.empty(N_FEATURES)
    for i in range(300):
        x = np.cumsum(rng.normal(size=(N_CH, LENGTH)), axis=1).astype(np.float32)
        x *= 2.0 ** rng.integers(-2, 3)
        if i % 4 == 0:
            x[rng.integers(N_CH), 30:60] = np.nan
        meta = {"sample_rate": 1.0 + i % 2, "group": "ABC"[i % 3], "level": rng.uniform(-4, 4)}
        compute_features(x, meta_scalars(meta)[0], buf, feat)
        u = uniform_logits(feat[None], w["W1"], w["b1"], w["W2"], w["b2"], bias)
        assert model.predict(Sample(x, meta)) == int((u + bias).argmax(1)[0])
