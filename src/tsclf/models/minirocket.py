"""MiniRocket features (Dempster, Schmidt & Webb, KDD 2021) in numba, plus a memory-light ridge.

TRAINING ONLY (diagnostic upper bounds): never imported by ``model.py`` or ``tsclf.inference``.
It uses ``parallel=True`` numba, which the inference path forbids.

Per channel, for each of the 84 length-9 kernels (weight -1 everywhere and +2 at 3 of the 9
positions) and each dilation ``d`` in ``DILATIONS``:

    C[t] = sum_k w_k x[t + (k - 4) d]

with zero padding when ``(kernel + dilation_index)`` is even (output over all ``L`` positions)
and no padding otherwise (only the ``L - 8 d`` valid positions). The kernel weights sum to 0, so
``C`` ignores offsets. Each (channel, kernel, dilation) gets ``N_BIAS`` biases from quantiles of
``C`` on random training samples; the feature is the PPV, the fraction of positions with
``C > bias``.

Preprocessing (``preprocess``): the v0/v1 despike + NaN interpolation, then per-channel robust
normalisation, so the features are invariant to ``level``, per-channel offsets and scales; the
relative log-scales are returned apart.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from numba import njit, prange

from tsclf.features.v0 import _fill

KLEN = 9
INDICES = np.array(list(combinations(range(KLEN), 3)), dtype=np.int64)  # (84, 3)
DILATIONS = np.array([1, 2, 3, 4, 6, 8, 11, 16, 23, 31], dtype=np.int64)
N_BIAS = 2
PHI = (np.sqrt(5.0) - 1.0) / 2.0  # golden-ratio low-discrepancy quantiles
MAD_TO_SIGMA = 1.4826
TINY = 1e-12


def n_conv_features(n_channels: int) -> int:
    return n_channels * len(INDICES) * len(DILATIONS) * N_BIAS


def preprocess(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, C, L) raw -> (normalised float64 (n, C, L), relative log-scale float64 (n, C))."""
    series = np.asarray(series)
    n, C, L = series.shape
    out = np.empty((n, C, L))
    rel = np.empty((n, C))
    buf = np.empty((C, L))
    nanfrac = np.empty(C)
    for j in range(n):
        _fill(np.ascontiguousarray(series[j]), buf, nanfrac)
        med = np.median(buf, axis=1, keepdims=True)
        mad = MAD_TO_SIGMA * np.median(np.abs(buf - med), axis=1, keepdims=True)
        sd = buf.std(axis=1, keepdims=True)
        scale = np.where(mad > TINY, mad, np.where(sd > TINY, sd, 1.0))
        out[j] = (buf - med) / scale
        ls = np.log(scale[:, 0])
        rel[j] = np.clip(ls - ls.mean(), -10.0, 10.0)
    return out, rel


@njit(cache=False)
def _conv(x, d, padded, a, b, c, shifted, ssum, cbuf):
    """Convolution of kernel (a, b, c) at dilation d; returns (lo, hi) valid range in cbuf."""
    L = x.shape[0]
    for k in range(KLEN):
        off = (k - 4) * d
        for t in range(L):
            u = t + off
            shifted[k, t] = x[u] if 0 <= u < L else 0.0
    for t in range(L):
        s = 0.0
        for k in range(KLEN):
            s += shifted[k, t]
        ssum[t] = s
    lo, hi = (0, L) if padded else (4 * d, L - 4 * d)
    for t in range(lo, hi):
        cbuf[t] = -ssum[t] + 3.0 * (shifted[a, t] + shifted[b, t] + shifted[c, t])
    return lo, hi


def fit_biases(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Biases (C, n_kernels, n_dil, N_BIAS) from random samples of normalised ``X`` (n, C, L)."""
    rng = np.random.default_rng(seed)
    n, C, L = X.shape
    nk, nd = len(INDICES), len(DILATIONS)
    biases = np.empty((C, nk, nd, N_BIAS))
    shifted, ssum, cbuf = np.empty((KLEN, L)), np.empty(L), np.empty(L)
    f = 0
    for ch in range(C):
        for j in range(nd):
            for i in range(nk):
                x = X[rng.integers(n), ch]
                a, b, c = INDICES[i]
                lo, hi = _conv(x, DILATIONS[j], (i + j) % 2 == 0, a, b, c, shifted, ssum, cbuf)
                q = ((np.arange(N_BIAS) + f + 1) * PHI) % 1.0
                biases[ch, i, j] = np.quantile(cbuf[lo:hi], q)
                f += N_BIAS
    return biases


@njit(cache=False, parallel=True)
def _transform(X, biases, indices, dilations):
    n, C, L = X.shape
    nk, nd, nb = indices.shape[0], dilations.shape[0], biases.shape[3]
    out = np.empty((n, C * nk * nd * nb), dtype=np.float32)
    for s in prange(n):
        shifted = np.empty((KLEN, L))
        ssum = np.empty(L)
        for ch in range(C):
            x = X[s, ch]
            for j in range(nd):
                d = dilations[j]
                for k in range(KLEN):
                    off = (k - 4) * d
                    for t in range(L):
                        u = t + off
                        shifted[k, t] = x[u] if 0 <= u < L else 0.0
                for t in range(L):
                    acc = 0.0
                    for k in range(KLEN):
                        acc += shifted[k, t]
                    ssum[t] = acc
                for i in range(nk):
                    a, b, c = indices[i, 0], indices[i, 1], indices[i, 2]
                    if (i + j) % 2 == 0:
                        lo, hi = 0, L
                    else:
                        lo, hi = 4 * d, L - 4 * d
                    base = ((ch * nk + i) * nd + j) * nb
                    for q in range(nb):
                        bias = biases[ch, i, j, q]
                        cnt = 0
                        for t in range(lo, hi):
                            v = -ssum[t] + 3.0 * (shifted[a, t] + shifted[b, t] + shifted[c, t])
                            if v > bias:
                                cnt += 1
                        out[s, base + q] = cnt / (hi - lo)
    return out


def transform(X: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """PPV features (n, C * 84 * n_dil * N_BIAS) float32 of normalised ``X`` (n, C, L)."""
    return _transform(np.ascontiguousarray(X, dtype=np.float64), biases, INDICES, DILATIONS)


def reference_transform(X: np.ndarray, biases: np.ndarray, kernels=None) -> np.ndarray:
    """Slow numpy reference of ``transform`` (tests only); columns of kernels not in
    ``kernels`` (default: all) are left NaN."""
    n, C, L = X.shape
    nk, nd, nb = len(INDICES), len(DILATIONS), biases.shape[3]
    out = np.full((n, C * nk * nd * nb), np.nan)
    for s in range(n):
        for ch in range(C):
            for i in range(nk) if kernels is None else kernels:
                w = -np.ones(KLEN)
                w[INDICES[i]] = 2.0
                for j in range(nd):
                    d = int(DILATIONS[j])
                    xp = np.concatenate([np.zeros(4 * d), X[s, ch], np.zeros(4 * d)])
                    conv = np.array(
                        [sum(w[k] * xp[t + k * d] for k in range(KLEN)) for t in range(L)]
                    )
                    if (i + j) % 2 != 0:
                        conv = conv[4 * d : L - 4 * d]
                    base = ((ch * nk + i) * nd + j) * nb
                    for q in range(nb):
                        out[s, base + q] = np.mean(conv > biases[ch, i, j, q])
    return out


CORR_PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def cross_channel_corr(X: np.ndarray) -> np.ndarray:
    """(n, 12): Pearson correlations between channels of ``X`` (n, 4, L) and of its diffs."""
    out = []
    for Z in (X, np.diff(X, axis=-1)):
        Z = Z - Z.mean(-1, keepdims=True)
        Z = Z / (np.sqrt((Z * Z).mean(-1, keepdims=True)) + TINY)
        out += [(Z[:, i] * Z[:, j]).mean(-1) for i, j in CORR_PAIRS]
    return np.stack(out, axis=1)


class GramRidge:
    """Ridge regression on standardised features from accumulated sufficient statistics.

    ``add(X, Y)`` chunk by chunk (X never stored), then ``solve(alpha)``; ``alpha`` is relative
    to the number of rows, so the same grid works for any n.
    """

    def __init__(self, p: int, m: int):
        self.n = 0
        self.s = np.zeros(p)
        self.G = np.zeros((p, p))
        self.XtY = np.zeros((p, m))
        self.sy = np.zeros(m)
        self._eig = None

    def add(self, X: np.ndarray, Y: np.ndarray) -> None:
        X64 = np.asarray(X, dtype=np.float64)
        self.n += len(X64)
        self.s += X64.sum(0)
        self.G += X64.T @ X64
        self.XtY += X64.T @ Y
        self.sy += Y.sum(0)

    def subset(self, cols: np.ndarray) -> GramRidge:
        """A ridge on the feature columns ``cols`` only (same rows), from the same statistics."""
        r = GramRidge(0, self.XtY.shape[1])
        r.n, r.sy = self.n, self.sy.copy()
        r.s, r.G, r.XtY = self.s[cols], self.G[np.ix_(cols, cols)], self.XtY[cols]
        return r

    def _prepare(self):
        n = self.n
        self.mu = self.s / n
        self.ymu = self.sy / n
        Gc = self.G - n * np.outer(self.mu, self.mu)
        self.sd = np.sqrt(np.maximum(np.diag(Gc) / n, 0.0)) + 1e-6
        Gs = Gc / np.outer(self.sd, self.sd)
        self.XtYs = (self.XtY - n * np.outer(self.mu, self.ymu)) / self.sd[:, None]
        lam, V = np.linalg.eigh(Gs)
        self._eig = (np.maximum(lam, 0.0), V, V.T @ self.XtYs)
        self.G = None  # free the big matrix

    def solve(self, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """(W, b) with predictions ``X @ W + b`` for relative ``alpha``."""
        if self._eig is None:
            self._prepare()
        lam, V, VtXY = self._eig
        Ws = V @ (VtXY / (lam + alpha * self.n)[:, None])
        W = Ws / self.sd[:, None]
        return W, self.ymu - self.mu @ W
