"""Cleaning for analysis: level removal, NaN interpolation and despiking.

These are analysis tools (vectorised numpy/scipy), not the inference kernels: the numba
runtime has its own implementation in ``tsclf.features``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tsclf.data.shift import remove_channel_swaps
from tsclf.eda.data import Split

SPIKE_K = 8.0  # robust z threshold (see the notebook, section 5.2: train p99.9 of the max is 8.6)


def interpolate_nan(x: np.ndarray) -> np.ndarray:
    """Linear interpolation of non-finite values along the last axis (float64 copy).

    Edges take the nearest finite value; a row with no finite value becomes 0.
    """
    out = np.array(x, dtype=np.float64)
    flat = out.reshape(-1, out.shape[-1])
    t = np.arange(flat.shape[1])
    bad = ~np.isfinite(flat)
    for r in np.flatnonzero(bad.any(axis=1)):
        b = bad[r]
        flat[r] = 0.0 if b.all() else np.where(b, np.interp(t, t[~b], flat[r, ~b]), flat[r])
    return out


def robust_z(x: np.ndarray) -> np.ndarray:
    """``|x - median| / (1.4826 * MAD)`` per row (last axis): distance in robust sigmas.

    A running-median residual is useless here: on smooth, locally monotone channels (ch3)
    the residual is exactly 0 most of the time, its MAD collapses and every point "spikes".
    """
    med = np.median(x, axis=-1, keepdims=True)
    s = 1.4826 * np.median(np.abs(x - med), axis=-1, keepdims=True)
    return np.abs(x - med) / np.maximum(s, 1e-12)


def despike(x: np.ndarray, k: float = SPIKE_K) -> tuple[np.ndarray, np.ndarray]:
    """Replace points with ``robust_z > k`` by linear interpolation.

    Parameters
    ----------
    x : np.ndarray
        Finite array ``(..., L)`` (interpolate NaN first).
    k : float
        Threshold in robust sigmas.

    Returns
    -------
    clean : np.ndarray
        Copy with the flagged points interpolated.
    mask : np.ndarray
        Boolean array, True where a spike was flagged.
    """
    mask = robust_z(x) > k
    y = np.where(mask, np.nan, x)
    return interpolate_nan(y), mask


@dataclass
class Prepared:
    """A split after cleaning, plus what was removed.

    Attributes
    ----------
    x : np.ndarray
        ``(n, 4, 256)`` float64: level removed, channel swaps undone (train only, if asked),
        NaN interpolated and spikes interpolated.
    nan_mask, spike_mask : np.ndarray
        ``(n, 4, 256)`` booleans of the original non-finite points and of the flagged spikes.
    max_z : np.ndarray
        ``(n, 4)`` largest robust z of each channel BEFORE despiking (spike amplitude).
    n_unswapped : int
        Samples whose channels were swapped back (0 unless ``unswap``).
    """

    split: Split
    x: np.ndarray
    nan_mask: np.ndarray
    spike_mask: np.ndarray
    max_z: np.ndarray
    n_unswapped: int


def prepare(split: Split, unswap: bool = False, spike_k: float | None = SPIKE_K) -> Prepared:
    """Clean a split for analysis: ``x - level``, (unswap), interpolate NaN, despike.

    Parameters
    ----------
    split : Split
        The data.
    unswap : bool
        Undo the label-dependent channel swaps of the train file with
        ``tsclf.data.shift.remove_channel_swaps`` (uses the labels: train/val only).
    spike_k : float or None
        Despiking threshold; None skips despiking.
    """
    series, n_unswapped = split.series, 0
    if unswap:
        series, n_unswapped = remove_channel_swaps(series, split.labels)
    nan_mask = ~np.isfinite(series)
    x = interpolate_nan(series) - split.meta["level"][:, None, None]
    max_z = robust_z(x).max(axis=-1)
    spike_mask = np.zeros_like(nan_mask)
    if spike_k is not None:
        x, spike_mask = despike(x, spike_k)
        spike_mask &= ~nan_mask  # interpolated NaN points are never called spikes
    return Prepared(split, x, nan_mask, spike_mask, max_z, n_unswapped)


def add_scaled_noise(x: np.ndarray, c: float, seed: int = 0, df: float | None = None) -> np.ndarray:
    """``x`` plus white noise of scale ``c * 1.4826 * MAD`` of each sample-channel.

    Gaussian by default; Student-t with ``df`` degrees of freedom (heavy tails) if given, with
    ``c`` then being the t scale (its sd is ``c * sqrt(df / (df - 2))`` for ``df > 2``). NaN in
    ``x`` stay NaN (the MAD ignores them). Used to test hypotheses about the test-time noise
    (EDA notebook, section 6).
    """
    rng = np.random.default_rng(seed)
    med = np.nanmedian(x, axis=-1, keepdims=True)
    sigma = 1.4826 * np.nanmedian(np.abs(x - med), axis=-1, keepdims=True)
    noise = rng.normal(size=x.shape) if df is None else rng.standard_t(df, size=x.shape)
    return x + noise * c * sigma
