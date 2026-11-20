"""Per-sample statistics of a prepared split.

Every function takes the cleaned ``(n, 4, 256)`` array of ``tsclf.eda.clean.Prepared`` (level
removed, NaN and spikes interpolated) unless stated otherwise. ``describe`` gathers the
statistics used across the notebook into one DataFrame (one row per sample).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsclf.eda.clean import Prepared

N_CH = 4
PAIRS = [(i, j) for i in range(N_CH) for j in range(i + 1, N_CH)]
ACF_LAGS = (1, 2, 4, 8, 16, 32)


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """Lengths of the runs of True in a 1-D boolean array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def gap_table(nan_mask: np.ndarray) -> pd.DataFrame:
    """One row per NaN gap: sample, channel, start and length."""
    rows = []
    for j, c in zip(*np.nonzero(nan_mask.any(axis=-1)), strict=True):
        m = nan_mask[j, c]
        d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        rows += [(j, c, s, e - s) for s, e in zip(starts, ends, strict=True)]
    return pd.DataFrame(rows, columns=["sample", "channel", "start", "length"])


def zscore(x: np.ndarray) -> np.ndarray:
    """Per-channel z-score along time."""
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-12)


def psd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodogram of each z-scored channel: ``(n, C, 129)`` power and frequencies (cycles/sample).

    Each channel is z-scored first, so the PSD describes the SHAPE of the spectrum (where the
    variance sits), not the amplitude.
    """
    z = zscore(x)
    return np.abs(np.fft.rfft(z, axis=-1)) ** 2 / x.shape[-1], np.fft.rfftfreq(x.shape[-1])


def acf(x: np.ndarray, lags=ACF_LAGS) -> np.ndarray:
    """Autocorrelation at ``lags``: ``(n, C, len(lags))``."""
    z = zscore(x)
    L = x.shape[-1]
    return np.stack([(z[..., : L - k] * z[..., k:]).sum(-1) / L for k in lags], -1)


def xcorr(x: np.ndarray, i: int, j: int, lags) -> np.ndarray:
    """Cross-correlation ``corr(ch_i(t), ch_j(t + lag))`` for each lag: ``(n, len(lags))``."""
    z = zscore(x)
    L = x.shape[-1]
    out = []
    for k in lags:
        a, b = (z[:, i, : L - k], z[:, j, k:]) if k >= 0 else (z[:, i, -k:], z[:, j, : L + k])
        out.append((a * b).sum(-1) / L)
    return np.stack(out, -1)


def moment(a: np.ndarray, p: int) -> np.ndarray:
    """Standardised moment of order ``p`` along the last axis (3 = skewness, 4 = kurtosis)."""
    c = a - a.mean(-1, keepdims=True)
    return (c**p).mean(-1) / (c.std(-1) ** p + 1e-12)


def time_reversal(x: np.ndarray, k: int) -> np.ndarray:
    """Normalised time-reversal asymmetry ``E[(x_{t+k} - x_t)^3] / E[(x_{t+k} - x_t)^2]^{3/2}``.

    Zero for any process whose statistics are invariant under time reversal (e.g. Gaussian
    linear processes); its sign tells "slow rise, fast fall" from "fast rise, slow fall".
    """
    d = x[..., k:] - x[..., :-k]
    return (d**3).mean(-1) / ((d**2).mean(-1) ** 1.5 + 1e-12)


def describe(prep: Prepared) -> pd.DataFrame:
    """Per-sample statistics used across the notebook (one row per sample).

    Columns (``_c{c}`` = channel c, ``_{i}{j}`` = channel pair):
    meta and label; ``nanfrac``/``ngaps`` (raw NaN), ``maxz`` (largest robust z before
    despiking), ``nspikes``; ``logmad`` (log robust scale) and ``logmad_rel`` (minus the
    sample mean over channels: group invariant), ``offz`` (median / MAD: offset in scale units),
    ``rough`` (log median |diff| - log MAD: high-frequency share), ``centroid`` (spectral
    centroid, cycles/sample), ``acf{k}``, ``acfsq{k}`` (ACF of the squared deviations:
    volatility clustering), ``skew``, ``kurt``, ``dskew``/``dkurt`` (moments of the first
    differences), ``trev{k}`` (time-reversal asymmetry); pairs: ``corr``, ``dcorr`` (of the
    first differences), ``lmadratio`` (log scale ratio).
    """
    x, sp = prep.x, prep.split
    n = len(x)
    med = np.median(x, -1)
    mad = np.median(np.abs(x - med[..., None]), -1) + 1e-12
    logmad = np.log(mad)
    d = np.diff(x, axis=-1)
    P, f = psd(x)
    A = acf(x)
    q = (x - x.mean(-1, keepdims=True)) ** 2
    Aq = acf(q, (1, 8, 32))
    cols: dict[str, np.ndarray] = {
        "label": sp.labels,
        "sample_rate": sp.meta["sample_rate"],
        "group": sp.meta["group"],
        "level": sp.meta["level"],
    }
    for c in range(N_CH):
        cols[f"nanfrac_c{c}"] = prep.nan_mask[:, c].mean(-1)
        cols[f"ngaps_c{c}"] = np.array([len(run_lengths(m)) for m in prep.nan_mask[:, c]])
        cols[f"maxz_c{c}"] = prep.max_z[:, c]
        cols[f"nspikes_c{c}"] = prep.spike_mask[:, c].sum(-1)
        cols[f"logmad_c{c}"] = logmad[:, c]
        cols[f"logmad_rel_c{c}"] = logmad[:, c] - logmad.mean(1)
        cols[f"offz_c{c}"] = med[:, c] / mad[:, c]
        cols[f"rough_c{c}"] = np.log(np.median(np.abs(d[:, c]), -1) + 1e-12) - logmad[:, c]
        cols[f"centroid_c{c}"] = (P[:, c, 1:] * f[1:]).sum(-1) / P[:, c, 1:].sum(-1)
        for i, k in enumerate(ACF_LAGS):
            cols[f"acf{k}_c{c}"] = A[:, c, i]
        for i, k in enumerate((1, 8, 32)):
            cols[f"acfsq{k}_c{c}"] = Aq[:, c, i]
        cols[f"skew_c{c}"] = moment(x[:, c], 3)
        cols[f"kurt_c{c}"] = moment(x[:, c], 4)
        cols[f"dskew_c{c}"] = moment(d[:, c], 3)
        cols[f"dkurt_c{c}"] = moment(d[:, c], 4)
        for k in (1, 3, 8):
            cols[f"trev{k}_c{c}"] = time_reversal(x[:, c], k)
    z, dz = zscore(x), zscore(d)
    for i, j in PAIRS:
        cols[f"corr_{i}{j}"] = (z[:, i] * z[:, j]).mean(-1)
        cols[f"dcorr_{i}{j}"] = (dz[:, i] * dz[:, j]).mean(-1)
        cols[f"lmadratio_{i}{j}"] = logmad[:, i] - logmad[:, j]
    df = pd.DataFrame(cols, index=pd.RangeIndex(n, name="sample"))
    df["set"] = sp.name
    return df


def feature_columns(df: pd.DataFrame, exclude=("label", "set", "group")) -> list[str]:
    """Numeric statistic columns of a ``describe`` frame (meta included except ``group``)."""
    return [c for c in df.columns if c not in exclude]


def lagged_regression(x: np.ndarray, target: int, source: int, lags, ar: bool = False) -> dict:
    """Least squares ``x_target(t) ~ sum_k b_k x_source(t - k) [+ a x_target(t - 1)]``.

    ``lags`` may be empty with ``ar=True``: the pure AR(1) baseline, to measure how much the
    source adds on top of the target's own persistence.

    Pooled over all samples (each channel mean-removed). Returns the coefficients and the
    R^2: how much of the target channel is a (delayed / filtered) copy of the source.
    """
    z = x - x.mean(-1, keepdims=True)
    lags = np.asarray(lags, dtype=int)
    t = np.arange(max([*lags.tolist(), 1]), x.shape[-1])
    cols = [z[:, source][:, t - k].ravel() for k in lags]
    if ar:
        cols.append(z[:, target][:, t - 1].ravel())
    A = np.stack(cols, 1)
    b = z[:, target][:, t].ravel()
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    r2 = 1.0 - np.var(b - A @ coef) / np.var(b)
    out = {f"b_lag{k}": v for k, v in zip(lags, coef[: len(lags)], strict=True)}
    if ar:
        out["a_ar1"] = coef[-1]
    return {"r2": r2, **out}
