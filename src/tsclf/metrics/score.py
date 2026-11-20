"""Official Score replica, the analytic estimator ``score_hat`` and (paired) bootstrap CIs.

Conventions
-----------
* Confusion matrix ``cm``: shape (K, K+2); rows = true class; columns = predicted class 0..K-1,
  then ``abstain`` (column K) and ``failed`` (column K+1: timeouts, exceptions, invalid outputs),
  exactly as ``harness.py`` stores it.
* Predictions ``y_pred``: model outputs. ``-1`` = abstain, ``0..K-1`` = class, else = failed.
* Rates per true class: ``a_k = c_k / n_k`` (recall), ``e_k = w_k / n_k`` (wrong, incl. failed).

See the ``scoring-theory`` skill for the derivations.
"""

from __future__ import annotations

import numpy as np

LAM = 0.33  # wrong_penalty (lambda)
EPS = 0.01  # floor of each class term
ALPHA = 0.5  # speed exponent
P = 2  # precision exponent
N_CLASSES = 8
TIME_BUDGET_S = 60.0
N_MAX_DEFAULT = 10_000_000  # harness max_scored_samples; refined by the speed-of-light run

# outcome codes used by the bootstrap
CORRECT, WRONG, ABSTAIN_OUTCOME = 0, 1, 2


def official_score(
    cm: np.ndarray, lam: float = LAM, eps: float = EPS, alpha: float = ALPHA, p: float = P
) -> float:
    """Exact replica of ``harness.class_geomean_score`` from a (K, K+2) confusion matrix."""
    cm = np.asarray(cm, dtype=float)
    K = cm.shape[0]
    n = np.maximum(cm.sum(1), 1)
    c = np.diag(cm[:, :K])
    w = cm.sum(1) - c - cm[:, K]
    t = n**alpha * (c - lam * w) / n * (c / n) ** p
    return float(np.exp(np.log(np.maximum(eps, t)).mean()))


def prediction_columns(y_pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Map model outputs to confusion-matrix columns (class, K = abstain, K+1 = failed)."""
    y_pred = np.asarray(y_pred)
    valid = (y_pred >= 0) & (y_pred < n_classes)
    return np.where(valid, y_pred, np.where(y_pred == -1, n_classes, n_classes + 1)).astype(
        np.int64
    )


def confusion_from_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES
) -> np.ndarray:
    """(K, K+2) confusion matrix in the harness layout."""
    cm = np.zeros((n_classes, n_classes + 2), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), prediction_columns(y_pred, n_classes)), 1)
    return cm


def class_rates(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-class ``a_k`` (correct rate) and ``e_k`` (wrong rate) from a confusion matrix."""
    cm = np.asarray(cm, dtype=float)
    K = cm.shape[0]
    n = np.maximum(cm.sum(1), 1)
    c = np.diag(cm[:, :K])
    w = cm.sum(1) - c - cm[:, K]
    return c / n, w / n


def n_scored(t_bar: float | np.ndarray, n_max: float = N_MAX_DEFAULT) -> np.ndarray:
    """Samples answered in the scored phase: ``min(60 / t_bar, n_max)``."""
    return np.minimum(TIME_BUDGET_S / np.asarray(t_bar, dtype=float), n_max)


def class_terms(
    a: np.ndarray,
    e: np.ndarray,
    t_bar: float | np.ndarray,
    n_max: float = N_MAX_DEFAULT,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    """Expected class terms ``T_k`` (floored at eps). Broadcasts over leading batch dims.

    ``a``, ``e``: (..., K); ``t_bar``: scalar or (...,) in seconds; ``prior``: test class
    proportions (default uniform, the convention that reproduces the slide examples).
    """
    a, e = np.asarray(a, dtype=float), np.asarray(e, dtype=float)
    K = a.shape[-1]
    prior = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, dtype=float)
    N = n_scored(t_bar, n_max)[..., None]
    t = (N * prior) ** ALPHA * (a - LAM * e) * a**P
    return np.maximum(EPS, t)


def score_hat(
    a: np.ndarray,
    e: np.ndarray,
    t_bar: float | np.ndarray,
    n_max: float = N_MAX_DEFAULT,
    prior: np.ndarray | None = None,
) -> float | np.ndarray:
    """Expected official Score given per-class rates and mean latency ``t_bar`` (seconds)."""
    s = np.exp(np.log(class_terms(a, e, t_bar, n_max, prior)).mean(-1))
    return float(s) if np.ndim(s) == 0 else s


def quality(a: np.ndarray, e: np.ndarray) -> float:
    """``Q = (prod_k (a_k - lam e_k) a_k^2)^(1/K)``; 0 if any class is at or below the floor."""
    q = (np.asarray(a) - LAM * np.asarray(e)) * np.asarray(a) ** P
    return float(np.exp(np.log(q).mean())) if np.all(q > 0) else 0.0


def outcomes(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    """Per-sample outcome code: CORRECT, WRONG (incl. failed) or ABSTAIN_OUTCOME."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = np.full(len(y_true), WRONG, dtype=np.int64)
    out[y_pred == y_true] = CORRECT
    out[y_pred == -1] = ABSTAIN_OUTCOME
    return out


def score_hat_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    t_bar: float,
    n_max: float = N_MAX_DEFAULT,
    n_classes: int = N_CLASSES,
) -> float:
    a, e = class_rates(confusion_from_predictions(y_true, y_pred, n_classes))
    return score_hat(a, e, t_bar, n_max)


def _resample_rates(
    y_true: np.ndarray,
    joint: np.ndarray,
    n_cat: int,
    n_boot: int,
    rng: np.random.Generator,
    n_classes: int,
) -> np.ndarray:
    """Class-stratified bootstrap of joint outcome categories: returns counts (B, K, n_cat).

    Resampling within each true class keeps n_k fixed, which matches score_hat's assumption
    that the test prior is fixed; only the per-class rates fluctuate. A multinomial draw over
    the category frequencies is exactly equivalent to resampling rows with replacement.
    """
    counts = np.zeros((n_boot, n_classes, n_cat), dtype=np.int64)
    for k in range(n_classes):
        m = y_true == k
        n_k = int(m.sum())
        if n_k == 0:
            continue
        freq = np.bincount(joint[m], minlength=n_cat) / n_k
        counts[:, k, :] = rng.multinomial(n_k, freq, size=n_boot)
    return counts


def _latency_noise(rng: np.random.Generator, n_boot: int, latency_rel_sd: float) -> np.ndarray:
    """Common multiplicative factor on latency (e.g. uncertainty of the Colab factor)."""
    if latency_rel_sd <= 0:
        return np.ones(n_boot)
    return np.exp(rng.normal(0.0, latency_rel_sd, size=n_boot))


def latency_point(t: float | np.ndarray) -> float:
    """Point estimate of a latency given as a scalar or as repeated benchmark means (median)."""
    return float(np.median(np.asarray(t, dtype=float)))


def _latency_draws(rng: np.random.Generator, t: float | np.ndarray, n_boot: int) -> np.ndarray:
    """Per-replicate latency of ONE model, drawn from its own repeated benchmarks.

    Each replicate takes one repeat at random: the spread is that of a single fresh benchmark,
    which is what makes two latency measurements differ. A scalar means "no repeats": the
    latency is then treated as exact, which overstates confidence in latency differences.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if len(t) == 1:
        return np.full(n_boot, t[0])
    return rng.choice(t, size=n_boot)


def bootstrap_score_hat_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    t_bar: float | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    n_max: float = N_MAX_DEFAULT,
    latency_rel_sd: float = 0.0,
    level: float = 0.95,
    n_classes: int = N_CLASSES,
) -> dict:
    """Point estimate and percentile CI of score_hat (class-stratified bootstrap).

    ``t_bar``: mean latency in seconds, or an array of repeated benchmark means.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int64)
    oc = outcomes(y_true, y_pred, n_classes)
    counts = _resample_rates(y_true, oc, 3, n_boot, rng, n_classes)
    n = np.maximum(counts.sum(-1), 1)
    a, e = counts[..., CORRECT] / n, counts[..., WRONG] / n
    t = _latency_draws(rng, t_bar, n_boot) * _latency_noise(rng, n_boot, latency_rel_sd)
    boot = score_hat(a, e, t, n_max)
    q = (1 - level) / 2
    return {
        "score_hat": score_hat_from_predictions(
            y_true, y_pred, latency_point(t_bar), n_max, n_classes
        ),
        "ci_low": float(np.quantile(boot, q)),
        "ci_high": float(np.quantile(boot, 1 - q)),
        "n_boot": n_boot,
    }


def paired_bootstrap_delta(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    t_a: float | np.ndarray,
    t_b: float | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    n_max: float = N_MAX_DEFAULT,
    latency_rel_sd: float = 0.0,
    level: float = 0.95,
    n_classes: int = N_CLASSES,
) -> dict:
    """Paired bootstrap of ``score_hat(B) - score_hat(A)`` on the same validation rows.

    Each bootstrap replicate resamples the same rows for both models, so the noise they share
    (which rows are hard) cancels in the difference. "B improves on A" requires ``ci_low > 0``.

    ``t_a``/``t_b``: mean latency (s) or arrays of repeated benchmark means of each model. Pass
    repeats: their spread is resampled independently per model, so a latency difference within
    benchmark noise does not count as an improvement. ``latency_rel_sd`` adds a factor common
    to both (e.g. the Colab factor), which mostly cancels in the difference.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int64)
    oa, ob = outcomes(y_true, pred_a, n_classes), outcomes(y_true, pred_b, n_classes)
    counts = _resample_rates(y_true, oa * 3 + ob, 9, n_boot, rng, n_classes)
    n = np.maximum(counts.sum(-1), 1)

    def rates(sel_c, sel_w):
        return counts[..., sel_c].sum(-1) / n, counts[..., sel_w].sum(-1) / n

    # joint category = 3 * outcome_a + outcome_b
    a_a, e_a = rates([0, 1, 2], [3, 4, 5])
    a_b, e_b = rates([0, 3, 6], [1, 4, 7])
    noise = _latency_noise(rng, n_boot, latency_rel_sd)
    ta = _latency_draws(rng, t_a, n_boot) * noise
    tb = _latency_draws(rng, t_b, n_boot) * noise
    delta = score_hat(a_b, e_b, tb, n_max) - score_hat(a_a, e_a, ta, n_max)
    s_a = score_hat_from_predictions(y_true, pred_a, latency_point(t_a), n_max, n_classes)
    s_b = score_hat_from_predictions(y_true, pred_b, latency_point(t_b), n_max, n_classes)
    q = (1 - level) / 2
    return {
        "score_hat_a": s_a,
        "score_hat_b": s_b,
        "delta": s_b - s_a,
        "ci_low": float(np.quantile(delta, q)),
        "ci_high": float(np.quantile(delta, 1 - q)),
        "p_delta_le_0": float(np.mean(delta <= 0)),
        "n_boot": n_boot,
    }
