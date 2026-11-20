"""Pairwise separability metrics (diagnostics): ROC AUC, best balanced accuracy, paired CI."""

from __future__ import annotations

import numpy as np


def auc(score: np.ndarray, pos: np.ndarray) -> float:
    """ROC AUC of ``score`` for the boolean labels ``pos`` (Mann-Whitney, average ranks)."""
    score, pos = np.asarray(score, dtype=np.float64), np.asarray(pos, dtype=bool)
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    # average ranks of ties: group equal consecutive values
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends = np.r_[starts[1:], len(s)]
    avg = 0.5 * (starts + ends - 1) + 1
    ranks[order] = np.repeat(avg, ends - starts)
    n1 = pos.sum()
    n0 = len(pos) - n1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_balanced_acc(score: np.ndarray, pos: np.ndarray) -> float:
    """Max over thresholds of (TPR + TNR) / 2."""
    pos = np.asarray(pos, dtype=bool)
    o = np.argsort(-np.asarray(score))
    tp = np.cumsum(pos[o]) / pos.sum()
    fp = np.cumsum(~pos[o]) / (~pos).sum()
    return float(0.5 * (1 + max(0.0, np.max(tp - fp))))


def paired_auc_ci(
    s_a: np.ndarray, s_b: np.ndarray, pos: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> list[float]:
    """CI95 of AUC(s_a) - AUC(s_b) on the same rows; bootstrap stratified by class."""
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, dtype=bool)
    i1, i0 = np.flatnonzero(pos), np.flatnonzero(~pos)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        d[b] = auc(s_a[idx], pos[idx]) - auc(s_b[idx], pos[idx])
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]
