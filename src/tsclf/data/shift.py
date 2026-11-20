"""Shift model v0: train -> test perturbations estimated from a first EDA of test_demo.

Observed on test_demo vs train (see the guide / EDA notes):
  * ~15 % of samples carry isolated spikes (1-2 points at 13-100+ MAD); train has none.
  * NaN rate ~2x (0.7 % -> 1.4 % of points; ~1.2 gaps per channel instead of 0.6, same lengths).
  * More high-frequency noise (median |diff| +25-35 %) and wider ranges / offsets.
  * Uniform class balance (train is 16 % ... 10 %).

``apply_shift`` draws one perturbation per sample. It is used (1) to augment training data and
(2) to build data/val_shifted.npz. The parameters are deliberately a bit wider than the point
estimates: we want robustness, not a replica of 400 demo samples.
"""

from __future__ import annotations

import numpy as np

DEFAULTS = {
    "p_spike": 0.15,
    "spike_mad": (13.0, 150.0),  # log-uniform amplitude, in channel MADs
    "noise_rel": (0.2, 1.1),  # white noise sigma, relative to the channel's median |diff|
    "gain_log_mu": 0.12,  # per-channel multiplicative gain, lognormal(mu, sd)
    "gain_log_sd": 0.15,
    "offset_sd": 1.0,  # per-channel additive offset (absolute units)
    "extra_gaps_per_ch": 0.6,  # Poisson mean of extra NaN gaps per channel
}


def _gap_length(rng: np.random.Generator) -> int:
    # train/test gaps: median 1, p90 11, p99 23
    return 1 if rng.random() < 0.6 else int(min(rng.geometric(1 / 8.0), 30))


def apply_shift(x: np.ndarray, rng: np.random.Generator, cfg: dict | None = None) -> np.ndarray:
    """Return a shifted float32 copy of one (C, L) series."""
    c = {**DEFAULTS, **(cfg or {})}
    y = np.array(x, dtype=np.float64)
    C, L = y.shape
    for ch in range(C):
        row = y[ch]
        fin = np.isfinite(row)
        if fin.sum() < 8:
            continue
        v = row[fin]
        med = np.median(v)
        mad = np.median(np.abs(v - med)) + 1e-9
        dmad = np.median(np.abs(np.diff(v))) + 1e-9
        row *= np.exp(rng.normal(c["gain_log_mu"], c["gain_log_sd"]))
        row += rng.normal(0.0, c["offset_sd"])
        row += rng.normal(0.0, rng.uniform(*c["noise_rel"]) * dmad, size=L)
        for _ in range(rng.poisson(c["extra_gaps_per_ch"])):
            g = _gap_length(rng)
            s = int(rng.integers(0, L))
            row[s : s + g] = np.nan
        y[ch] = row
        q = 1.0 - (1.0 - c["p_spike"]) ** (1.0 / C)  # P(sample has >= 1 spiky channel) = p_spike
        if rng.random() < q:
            for _ in range(int(rng.integers(1, 3))):
                t = int(rng.integers(0, L))
                amp = np.exp(rng.uniform(*np.log(c["spike_mad"]))) * mad
                y[ch, t] = np.nanmedian(row) + rng.choice((-1.0, 1.0)) * amp
    return y.astype(np.float32)


def _log_mad(x: np.ndarray) -> float:
    v = x[np.isfinite(x)]
    return float(np.log(np.median(np.abs(v - np.median(v))) + 1e-9)) if v.size > 8 else 0.0


def _log_rough(x: np.ndarray) -> float:
    d = np.diff(x)
    d = d[np.isfinite(d)]
    return float(np.log(np.median(np.abs(d)) + 1e-9)) - _log_mad(x) if d.size > 8 else 0.0


def remove_channel_swaps(series: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Undo the label-dependent channel swaps of the TRAIN file (absent in test_demo).

    In train, ~50 % of class-6 samples have channels 0 <-> 2 swapped (P(scale ch0 < ch2) = 0.51
    vs ~0.08 for other classes and 0.00 for class 6 in test_demo) and ~50 % of class-3 samples
    have channels 2 <-> 3 swapped (P(roughness ch2 > ch3) = 0.49 vs 0.99). Left alone, the model
    learns "swapped channels => class 6/3", a shortcut the test does not have. Returns a copy and
    the number of samples swapped back.
    """
    out = np.array(series, copy=True)
    n = 0
    for j in np.flatnonzero(labels == 6):
        if _log_mad(out[j, 0]) < _log_mad(out[j, 2]):
            out[j, [0, 2]] = out[j, [2, 0]]
            n += 1
    for j in np.flatnonzero(labels == 3):
        if _log_rough(out[j, 2]) < _log_rough(out[j, 3]):
            out[j, [2, 3]] = out[j, [3, 2]]
            n += 1
    return out, n


def shift_batch(series: np.ndarray, seed: int, cfg: dict | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([apply_shift(s, rng, cfg) for s in series])


def uniform_class_subsample(labels: np.ndarray, seed: int) -> np.ndarray:
    """Row indices with the same count per class (the smallest class count): uniform prior."""
    rng = np.random.default_rng(seed)
    n = np.bincount(labels).min()
    idx = [rng.choice(np.flatnonzero(labels == k), n, replace=False) for k in np.unique(labels)]
    return np.sort(np.concatenate(idx))
