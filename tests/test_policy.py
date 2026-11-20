import numpy as np
import pytest

from tsclf.decision.policy import (
    DEFAULT_TAUS,
    DecisionPolicy,
    fit_coordinate_ascent,
    fit_damped_iteration,
    fit_robust_coordinate_ascent,
    pair_shifts,
    weights,
    worst_case_objective,
)
from tsclf.metrics.score import class_rates, confusion_from_predictions, score_hat

pytestmark = pytest.mark.fast
K = 8


def simulate(separation: np.ndarray, n: int, seed: int):
    """Gaussian logits: the true class gets +separation_k; imbalanced class counts."""
    rng = np.random.default_rng(seed)
    p = np.linspace(1.5, 1.0, K)
    y = rng.choice(K, size=n, p=p / p.sum())
    z = rng.normal(size=(n, K))
    z[np.arange(n), y] += separation[y]
    return z, y


def score_of(y, pred) -> float:
    a, e = class_rates(confusion_from_predictions(y, pred))
    return score_hat(a, e, t_bar=1e-4)


def fit_and_eval(separation, fitter, **kw):
    z_fit, y_fit = simulate(separation, 8000, seed=0)
    z_ev, y_ev = simulate(separation, 8000, seed=1)
    policy = fitter(z_fit, y_fit, **kw)
    return score_of(y_ev, z_ev.argmax(1)), score_of(y_ev, policy.predict(z_ev)), policy


HETERO = np.array([0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6])
HOMO = np.full(K, 2.0)


@pytest.mark.parametrize("fitter", [fit_coordinate_ascent, fit_damped_iteration])
def test_policy_beats_argmax_with_heterogeneous_difficulty(fitter):
    base, fitted, _ = fit_and_eval(HETERO, fitter)
    assert fitted > 1.05 * base, (base, fitted)


@pytest.mark.parametrize("fitter", [fit_coordinate_ascent, fit_damped_iteration])
def test_policy_does_not_hurt_with_homogeneous_difficulty(fitter):
    base, fitted, _ = fit_and_eval(HOMO, fitter)
    assert fitted >= 0.98 * base, (base, fitted)


def test_weak_classes_get_larger_bias():
    _, _, policy = fit_and_eval(HETERO, fit_coordinate_ascent)
    assert policy.log_bias[0] > policy.log_bias[-1]


def test_abstention_never_hurts_on_fit_set():
    z, y = simulate(HETERO, 8000, seed=0)
    plain = fit_coordinate_ascent(z, y)
    with_abstain = fit_coordinate_ascent(z, y, abstain_taus=DEFAULT_TAUS)
    assert score_of(y, with_abstain.predict(z)) >= score_of(y, plain.predict(z)) - 1e-9


def test_policy_roundtrip_and_identity():
    z, _ = simulate(HOMO, 100, seed=2)
    assert np.array_equal(DecisionPolicy.identity(K).predict(z), z.argmax(1))
    p = DecisionPolicy(np.arange(K) * 0.1, 1.5, 0.5, np.ones(K))
    q = DecisionPolicy.from_dict(p.to_dict())
    assert np.array_equal(p.predict(z), q.predict(z))


def test_weights_match_skill_values():
    W, H = weights(np.array([0.6, 0.8, 0.9]), np.array([0.4, 0.2, 0.1]))
    np.testing.assert_allclose(W, [6.2, 4.3, 3.8], atol=0.05)
    assert np.all(H > 0)


def confusable_pair(n: int, seed: int):
    """Classes 6/7 nearly a coin flip, as in the data; the others well separated."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, size=n)
    z = rng.normal(size=(n, K))
    z[np.arange(n), y] += 3.0
    pair = y >= 6
    z[pair, 6] = z[pair, 7] = 3.0 + rng.normal(size=pair.sum())
    z[pair, 6] += rng.normal(scale=0.6, size=pair.sum()) + np.where(y[pair] == 6, 0.25, 0.0)
    return z, y


def test_robust_fit_does_not_lose_its_own_worst_case_and_matches_nominal_without_shifts():
    z, y = confusable_pair(12_000, 0)
    shifts = pair_shifts(K, delta=0.3)
    nominal = fit_coordinate_ascent(z, y, t_bar=26e-6)
    robust = fit_robust_coordinate_ascent(z, y, shifts, t_bar=26e-6)
    start = DecisionPolicy.identity(K)  # coordinate ascent starts at b = 0 and never goes down
    wc_r = worst_case_objective(y, z, robust, shifts, 26e-6)
    assert wc_r >= worst_case_objective(y, z, start, shifts, 26e-6) - 1e-12
    assert np.isfinite(worst_case_objective(y, z, nominal, shifts, 26e-6))
    only_zero = fit_robust_coordinate_ascent(z, y, [np.zeros(K)], t_bar=26e-6)
    np.testing.assert_allclose(only_zero.log_bias, nominal.log_bias)


def test_pair_shifts_are_zero_sum_offsets():
    s = pair_shifts(8, ((6, 7),), 0.2)
    assert len(s) == 3 and np.allclose(s[0], 0) and s[1][6] == 0.2 and s[1][7] == -0.2
    assert all(abs(v.sum()) < 1e-12 for v in s)
