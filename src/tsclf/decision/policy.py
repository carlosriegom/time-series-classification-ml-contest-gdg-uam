"""Score-optimal decision rule: per-class biases on uniform-prior log-posteriors + abstention.

Rule (see the ``scoring-theory`` skill)::

    y_hat = argmax_j  log u_j / T + b_j                     (b_j ~ log W_j)
    abstain if  u_yhat * exp(b_yhat) <= tau * sum_k u_k H_k

with ``W_k = (1+lam)/D_k + 2/a_k``, ``H_k = lam/D_k`` and ``D_k = a_k - lam e_k``. The biases are
fitted on held-out predictions by coordinate ascent on the empirical score, or by a damped
fixed-point iteration on ``log W``. Inference cost: K additions and one argmax.

numpy only (allowed on the inference path).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tsclf.metrics.score import LAM, class_rates, class_terms, confusion_from_predictions

# Expected Colab latency (s) used to set N in the fitting objective; pass the run's estimate.
DEFAULT_T_BAR = 1e-5
DEFAULT_GRID = np.round(np.arange(-4.0, 4.0001, 0.1), 10)
# Biases are centred, so exp(b_k) = W_k / G (G = geometric mean of W): the theoretical tau is
# ~1/G ~ 0.15-0.3. Log-spaced grid around it, plus 0 (= never abstain).
DEFAULT_TAUS = (0.0, *np.round(np.geomspace(0.05, 2.0, 17), 4).tolist())


def weights(a: np.ndarray, e: np.ndarray, lam: float = LAM, floor: float = 1e-3):
    """Marginal value of a correct answer ``W_k`` and cost of a wrong one ``H_k``."""
    a, e = np.asarray(a, dtype=float), np.asarray(e, dtype=float)
    D = np.maximum(a - lam * e, floor)
    return (1 + lam) / D + 2 / np.maximum(a, floor), lam / D


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    m = z.max(-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))


def empirical_objective(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int, t_bar: float = DEFAULT_T_BAR
) -> float:
    """Mean log class term at a fixed N with uniform prior (monotone in score_hat).

    Using a uniform prior makes the objective independent of the class balance of the
    validation set, like the decision rule itself. ``t_bar`` (expected Colab latency) sets N,
    and therefore where the eps floor starts to bind.
    """
    a, e = class_rates(confusion_from_predictions(y_true, y_pred, n_classes))
    return float(np.log(class_terms(a, e, t_bar=t_bar)).mean())


@dataclass
class DecisionPolicy:
    log_bias: np.ndarray
    temperature: float = 1.0
    abstain_tau: float = 0.0  # 0 = never abstain
    abstain_h: np.ndarray | None = field(default=None)  # H_k used by the abstention test

    @classmethod
    def identity(cls, n_classes: int) -> DecisionPolicy:
        return cls(log_bias=np.zeros(n_classes))

    def predict(self, log_u: np.ndarray) -> np.ndarray:
        """Decisions for log-posteriors or logits ``(n, K)``; -1 = abstain."""
        lp = log_softmax(np.atleast_2d(log_u) / self.temperature)
        s = lp + self.log_bias
        pred = s.argmax(-1)
        if self.abstain_tau > 0 and self.abstain_h is not None:
            rows = np.arange(len(pred))
            value = np.exp(s[rows, pred])
            cost = self.abstain_tau * (np.exp(lp) @ self.abstain_h)
            pred = np.where(value <= cost, -1, pred)
        return pred

    def to_dict(self) -> dict:
        return {
            "log_bias": [float(b) for b in self.log_bias],
            "temperature": float(self.temperature),
            "abstain_tau": float(self.abstain_tau),
            "abstain_h": None if self.abstain_h is None else [float(h) for h in self.abstain_h],
        }

    @classmethod
    def from_dict(cls, d: dict) -> DecisionPolicy:
        h = d.get("abstain_h")
        return cls(
            log_bias=np.asarray(d["log_bias"], dtype=float),
            temperature=float(d.get("temperature", 1.0)),
            abstain_tau=float(d.get("abstain_tau", 0.0)),
            abstain_h=None if h is None else np.asarray(h, dtype=float),
        )


def _fit_abstention(
    policy: DecisionPolicy, log_u, y, taus, n_classes, t_bar: float = DEFAULT_T_BAR
) -> DecisionPolicy:
    """Pick tau (and H from the current per-class rates) maximizing the empirical objective."""
    a, e = class_rates(confusion_from_predictions(y, policy.predict(log_u), n_classes))
    policy.abstain_h = weights(a, e)[1]
    best_tau, best = 0.0, -np.inf
    for tau in taus:
        policy.abstain_tau = tau
        obj = empirical_objective(y, policy.predict(log_u), n_classes, t_bar)
        if obj > best + 1e-12:
            best_tau, best = tau, obj
    policy.abstain_tau = best_tau
    return policy


def fit_coordinate_ascent(
    log_u: np.ndarray,
    y: np.ndarray,
    temperature: float = 1.0,
    grid: np.ndarray = DEFAULT_GRID,
    sweeps: int = 4,
    abstain_taus: tuple[float, ...] | None = None,
    t_bar: float = DEFAULT_T_BAR,
) -> DecisionPolicy:
    """Coordinate ascent on the biases ``b_k`` maximizing the empirical score.

    For each class only the decision between "class k" and "best other class" changes, so
    every grid candidate costs O(n).
    """
    y = np.asarray(y, dtype=np.int64)
    lp = log_softmax(np.asarray(log_u) / temperature)
    n, K = lp.shape
    b = np.zeros(K)
    rows = np.arange(n)
    for _ in range(sweeps):
        changed = False
        for k in range(K):
            s = lp + b
            s[:, k] = -np.inf
            other = s.argmax(-1)
            other_val = s[rows, other]
            best_v, best_obj = b[k], -np.inf
            for v in grid:
                pred = np.where(lp[:, k] + v > other_val, k, other)
                obj = empirical_objective(y, pred, K, t_bar)
                if obj > best_obj + 1e-12 or (abs(obj - best_obj) <= 1e-12 and v == b[k]):
                    best_v, best_obj = v, obj
            changed |= best_v != b[k]
            b[k] = best_v
        if not changed:
            break
    policy = DecisionPolicy(log_bias=b - b.mean(), temperature=temperature)
    if abstain_taus:
        policy = _fit_abstention(policy, log_u, y, abstain_taus, K, t_bar)
    return policy


def pair_shifts(n_classes: int, pairs=((6, 7),), delta: float = 0.2) -> list[np.ndarray]:
    """Logit offset vectors: none, and +-delta between the two classes of each pair."""
    shifts = [np.zeros(n_classes)]
    for a, b in pairs:
        for sign in (1.0, -1.0):
            v = np.zeros(n_classes)
            v[a], v[b] = sign * delta, -sign * delta
            shifts.append(v)
    return shifts


def worst_case_objective(y, log_u, policy: DecisionPolicy, shifts, t_bar: float = DEFAULT_T_BAR):
    """min over ``shifts`` of the empirical objective of ``policy`` on ``log_u + shift``."""
    K = log_u.shape[1]
    return min(
        empirical_objective(y, policy.predict(np.asarray(log_u) + sv), K, t_bar) for sv in shifts
    )


def fit_robust_coordinate_ascent(
    log_u: np.ndarray,
    y: np.ndarray,
    shifts: list[np.ndarray],
    temperature: float = 1.0,
    grid: np.ndarray = DEFAULT_GRID,
    sweeps: int = 4,
    t_bar: float = DEFAULT_T_BAR,
) -> DecisionPolicy:
    """``fit_coordinate_ascent`` maximising the WORST empirical score over logit ``shifts``.

    Each shift is a vector added to the log-posteriors (e.g. ``pair_shifts``: the test sitting a
    little more towards class 6 or towards class 7 than the fitting data). Plain words: biases
    that do well even if the confusable pair is a bit off, not only in the nominal case.
    """
    y = np.asarray(y, dtype=np.int64)
    lp = log_softmax(np.asarray(log_u) / temperature)
    n, K = lp.shape
    b = np.zeros(K)
    rows = np.arange(n)
    # shifts live in the units of ``log_u`` (as ``policy.predict(log_u + shift)`` applies them)
    shifts = [np.asarray(sv, dtype=float) / temperature for sv in shifts]
    for _ in range(sweeps):
        changed = False
        for k in range(K):
            per_shift = []
            for sv in shifts:
                s = lp + b + sv
                s[:, k] = -np.inf
                other = s.argmax(-1)
                per_shift.append((other, s[rows, other], sv[k]))
            best_v, best_obj = b[k], -np.inf
            for v in grid:
                obj = min(
                    empirical_objective(y, np.where(lp[:, k] + v + sk > ov, k, other), K, t_bar)
                    for other, ov, sk in per_shift
                )
                if obj > best_obj + 1e-12 or (abs(obj - best_obj) <= 1e-12 and v == b[k]):
                    best_v, best_obj = v, obj
            changed |= best_v != b[k]
            b[k] = best_v
        if not changed:
            break
    return DecisionPolicy(log_bias=b - b.mean(), temperature=temperature)


def fit_damped_iteration(
    log_u: np.ndarray,
    y: np.ndarray,
    temperature: float = 1.0,
    damping: float = 0.8,
    iters: int = 60,
    abstain_taus: tuple[float, ...] | None = None,
    t_bar: float = DEFAULT_T_BAR,
) -> DecisionPolicy:
    """Damped fixed point ``log w <- damping log w + (1 - damping) log W(rates(w))``.

    The full-step iteration oscillates and collapses onto one class; damping fixes that.
    Returns the iterate with the best empirical objective.
    """
    y = np.asarray(y, dtype=np.int64)
    lp = log_softmax(np.asarray(log_u) / temperature)
    K = lp.shape[1]
    logw = np.zeros(K)
    best_w, best_obj = logw.copy(), -np.inf
    for _ in range(iters):
        pred = (lp + logw).argmax(-1)
        obj = empirical_objective(y, pred, K, t_bar)
        if obj > best_obj:
            best_w, best_obj = logw.copy(), obj
        a, e = class_rates(confusion_from_predictions(y, pred, K))
        logw = damping * logw + (1 - damping) * np.log(weights(a, e)[0])
        logw -= logw.mean()
    policy = DecisionPolicy(log_bias=best_w, temperature=temperature)
    if abstain_taus:
        policy = _fit_abstention(policy, log_u, y, abstain_taus, K, t_bar)
    return policy
