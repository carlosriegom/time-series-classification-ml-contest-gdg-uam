import math
from types import SimpleNamespace

import numpy as np
import pytest
from harness import class_geomean_score

from tsclf.metrics.score import (
    bootstrap_score_hat_ci,
    class_rates,
    confusion_from_predictions,
    official_score,
    paired_bootstrap_delta,
    quality,
    score_hat,
)

pytestmark = pytest.mark.fast
K = 8


def random_confusion(rng: np.random.Generator) -> np.ndarray:
    """Random (K, K+2) matrix mixing good, floor, empty and abstaining classes."""
    cm = np.zeros((K, K + 2), dtype=np.int64)
    for k in range(K):
        kind = rng.choice(["good", "bad", "empty", "abstain", "tiny"], p=[0.5, 0.2, 0.1, 0.1, 0.1])
        if kind == "empty":
            continue
        n = int(rng.integers(1, 5) if kind == "tiny" else rng.integers(10, 50_000))
        p = rng.dirichlet(np.ones(K + 2) * 0.3)
        if kind == "good":
            p[k] += rng.uniform(1, 20)
        if kind == "abstain":
            p[K] += rng.uniform(1, 10)
        cm[k] = rng.multinomial(n, p / p.sum())
    return cm


def harness_score(cm: np.ndarray) -> float:
    return class_geomean_score(
        SimpleNamespace(n_classes=K, confusion=cm.tolist(), wrong_penalty=0.33)
    )


def test_official_score_matches_harness_on_random_matrices():
    rng = np.random.default_rng(0)
    floors = 0
    for _ in range(200):
        cm = random_confusion(rng)
        ours, theirs = official_score(cm), harness_score(cm)
        assert math.isclose(ours, theirs, rel_tol=1e-12, abs_tol=1e-12), (ours, theirs)
        floors += official_score(cm) < 1  # some matrices must hit the eps floor
    assert floors > 0


def test_edge_matrices_match_harness():
    for cm in [
        np.zeros((K, K + 2), dtype=np.int64),
        np.eye(K, K + 2, dtype=np.int64) * 100,  # perfect
        np.tile(np.r_[np.zeros(K), 5, 5], (K, 1)).astype(int),
    ]:
        assert math.isclose(official_score(cm), harness_score(cm), rel_tol=1e-12, abs_tol=1e-12)


def test_sqrt_n_law():
    rng = np.random.default_rng(1)
    cm = np.zeros((K, K + 2), dtype=np.int64)
    for k in range(K):
        p = np.full(K + 2, 0.02)
        p[k] = 1.0
        cm[k] = rng.multinomial(1000, p / p.sum())
    assert math.isclose(official_score(4 * cm), 2 * official_score(cm), rel_tol=1e-12)


@pytest.mark.parametrize(
    ("latency_ms", "acc", "expected"),
    [(1, 0.80, 40.7), (2, 0.90, 43.0), (4, 0.95, 36.5), (1, 1.00, 86.6)],
)
def test_slide_examples(latency_ms, acc, expected):
    a = np.full(K, acc)
    assert abs(score_hat(a, 1 - a, latency_ms / 1000) - expected) < 0.05


def test_score_hat_equals_official_on_balanced_counts():
    rng = np.random.default_rng(2)
    n_k, t_bar = 7500, 1e-3  # N = 60 / 1 ms = 60000 = 8 * 7500
    cm = np.zeros((K, K + 2), dtype=np.int64)
    for k in range(K):
        p = rng.dirichlet(np.ones(K + 2))
        p[k] += 3
        cm[k] = rng.multinomial(n_k, p / p.sum())
    a, e = class_rates(cm)
    assert math.isclose(score_hat(a, e, t_bar), official_score(cm), rel_tol=1e-9)


def test_confusion_layout_and_quality():
    y = np.array([0, 0, 1, 2, 3])
    pred = np.array([0, -1, 5, 9, 3])  # correct, abstain, wrong, invalid (failed), correct
    cm = confusion_from_predictions(y, pred)
    assert cm[0, 0] == 1 and cm[0, K] == 1 and cm[1, 5] == 1 and cm[2, K + 1] == 1
    a, e = class_rates(cm)
    assert a[0] == 0.5 and e[0] == 0 and e[2] == 1
    assert quality(np.full(K, 0.9), np.full(K, 0.1)) > 0
    assert quality(np.r_[np.full(K - 1, 0.9), 0.1], np.r_[np.full(K - 1, 0.1), 0.9]) == 0


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(3)
    y = rng.integers(0, K, 4000)
    pred = np.where(rng.random(4000) < 0.8, y, rng.integers(0, K, 4000))
    r = bootstrap_score_hat_ci(y, pred, 1e-4, n_boot=500)
    assert r["ci_low"] < r["score_hat"] < r["ci_high"]


def test_paired_bootstrap_identical_and_better_models():
    rng = np.random.default_rng(4)
    y = rng.integers(0, K, 4000)
    pred_a = np.where(rng.random(4000) < 0.7, y, rng.integers(0, K, 4000))
    same = paired_bootstrap_delta(y, pred_a, pred_a, 1e-4, 1e-4, n_boot=300)
    assert same["delta"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    pred_b = np.where(rng.random(4000) < 0.5, y, pred_a)  # strictly fixes some errors
    better = paired_bootstrap_delta(y, pred_a, pred_b, 1e-4, 1e-4, n_boot=500)
    assert better["ci_low"] > 0
    faster = paired_bootstrap_delta(y, pred_a, pred_a, 1e-4, 0.25e-4, n_boot=300)
    assert math.isclose(faster["score_hat_b"], 2 * faster["score_hat_a"], rel_tol=1e-12)


def test_paired_bootstrap_latency_within_noise_is_not_an_improvement():
    rng = np.random.default_rng(5)
    y = rng.integers(0, K, 4000)
    pred = np.where(rng.random(4000) < 0.8, y, rng.integers(0, K, 4000))
    # same predictions, two benchmark campaigns of the same model (5 repeats, ~5 % spread)
    t_a = 10e-6 * np.exp(rng.normal(0, 0.05, 5))
    t_b = 0.99 * 10e-6 * np.exp(rng.normal(0, 0.05, 5))
    r = paired_bootstrap_delta(y, pred, pred, t_a, t_b, n_boot=1000)
    assert r["ci_low"] < 0 < r["ci_high"], r
    # a clearly faster model (4x) is still detected with repeats
    fast = paired_bootstrap_delta(y, pred, pred, t_a, t_a / 4, n_boot=1000)
    assert fast["ci_low"] > 0
