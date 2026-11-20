"""Shift model v1: train -> test perturbations ESTIMATED by fixed rules from test-like samples.

Pre-registered in experiments/prereg/20261110-shift-v1.md; motivated by the EDA
(notebooks/01_eda_data_and_shift.ipynb, section 7). Unlike v0 (hand-set constants), every
test-derived parameter comes from a fixed rule applied to a set "A" of test-like samples, so the
whole procedure can be validated by cross-fitting (scripts/shift_crossfit.py).

Rules (sigma = robust sd of a sample-channel, 1.4826 * MAD):
  1. undo the label-dependent channel swaps of the train file (as v0);
  2. classes 2 and 6: remove the train-only ch3 offset (delta_k * MAD, estimated on train);
  3. noise: s_c * u * sigma * (sqrt(1 - rho) T_c + sqrt(rho) T_common), T ~ Student-t(3),
     u ~ U(2/3, 4/3) per sample-channel; s_c matches the median roughness of channel c in A
     (grid 0-0.5, step 0.01), rho matches the median dcorr of the pairs (0,2) and (1,2)
     (grid 0-0.8, step 0.05), which are uncorrelated in train;
  4. level: x <- x - level + level', level' ~ U(min_A, max_A), independent of the class;
  5. spikes: rate, spiky channels per sample, points per channel and amplitude (in sigma of the
     noisy channel) resampled from the spikes detected in A (robust z > 8); random sign;
  6. NaN: extra gaps per channel ~ Poisson(lambda_A - lambda_train), lengths from train;
  7. no per-channel offset, no gain.
Training/evaluation only: never imported by inference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from tsclf.data.shift import remove_channel_swaps

T_DF = 3.0
NOISE_GRID = np.round(np.arange(0.0, 0.501, 0.01), 2)
RHO_GRID = np.round(np.arange(0.0, 0.801, 0.05), 2)
U_RANGE = (2 / 3, 4 / 3)
SPIKE_Z = 8.0
OFFSET_CLASSES = (2, 6)


@dataclass
class ShiftV1Params:
    """Everything apply_shift_v1 needs (JSON/YAML serialisable via ``to_dict``)."""

    level_range: tuple[float, float]
    noise_scale: list[float]  # s_c per channel
    common_share: float  # rho
    spike_rate: float  # P(sample has spikes)
    spike_channels: list[int] = field(default_factory=lambda: [1])  # spiky channels per sample
    spike_points: list[int] = field(default_factory=lambda: [1])  # points per spiky channel
    spike_amp: list[float] = field(default_factory=lambda: [15.0])  # amplitude in sigma
    extra_gaps_per_ch: float = 0.0
    gap_lengths: dict[int, int] = field(default_factory=lambda: {1: 1})  # length -> count
    ch3_offset: dict[int, float] = field(default_factory=dict)  # class -> delta (in MAD)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["level_range"] = list(self.level_range)
        d["gap_lengths"] = {int(k): int(v) for k, v in self.gap_lengths.items()}
        d["ch3_offset"] = {int(k): float(v) for k, v in self.ch3_offset.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ShiftV1Params:
        d = dict(d)
        d["level_range"] = tuple(d["level_range"])
        d["gap_lengths"] = {int(k): int(v) for k, v in d["gap_lengths"].items()}
        d["ch3_offset"] = {int(k): float(v) for k, v in d["ch3_offset"].items()}
        return cls(**d)


# ------------------------------------------------------------------------------- helpers


def _robust_sigma(x: np.ndarray) -> np.ndarray:
    """1.4826 * MAD along the last axis (NaN ignored), keepdims."""
    med = np.nanmedian(x, axis=-1, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=-1, keepdims=True)


def _median_roughness(x: np.ndarray) -> np.ndarray:
    """Median over samples of log(median |diff|) - log(MAD), per channel. ``x`` finite."""
    med = np.median(x, -1, keepdims=True)
    mad = np.median(np.abs(x - med), -1) + 1e-12
    rough = np.log(np.median(np.abs(np.diff(x, axis=-1)), -1) + 1e-12) - np.log(mad)
    return np.median(rough, 0)


def _median_dcorr(x: np.ndarray, pairs=((0, 2), (1, 2))) -> float:
    """Mean over ``pairs`` of the median correlation of first differences. ``x`` finite."""
    d = np.diff(x, axis=-1)
    d = (d - d.mean(-1, keepdims=True)) / (d.std(-1, keepdims=True) + 1e-12)
    return float(np.mean([np.median((d[:, i] * d[:, j]).mean(-1)) for i, j in pairs]))


def _gaps(nan_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """(gap lengths, number of sample-channels) from a (n, C, L) NaN mask."""
    m = nan_mask.reshape(-1, nan_mask.shape[-1]).astype(np.int8)
    d = np.diff(
        np.concatenate([np.zeros((len(m), 1), np.int8), m, np.zeros((len(m), 1), np.int8)], 1),
        axis=1,
    )
    starts, ends = np.nonzero(d == 1), np.nonzero(d == -1)
    return ends[1] - starts[1], len(m)


def _clean(series: np.ndarray, level: np.ndarray) -> np.ndarray:
    from tsclf.eda.clean import despike, interpolate_nan

    x, _ = despike(interpolate_nan(series) - level[:, None, None])
    return x


def _t_noise(rng, shape, df=T_DF):
    return rng.standard_t(df, size=shape)


# ------------------------------------------------------------------------------- estimation


def estimate_shift_v1(
    test_series: np.ndarray,
    test_meta: dict,
    train_series: np.ndarray,
    train_labels: np.ndarray,
    train_meta: dict,
    seed: int = 0,
) -> ShiftV1Params:
    """Estimate the v1 parameters with the fixed rules of the module docstring.

    ``test_*``: the test-like set A (labels are NOT used). ``train_*``: a train-split sample
    (never val rows), used for the train baselines (noise matching, NaN and spike rates, gap
    lengths, ch3 offset of classes 2/6).
    """
    from tsclf.eda.clean import interpolate_nan, robust_z

    rng = np.random.default_rng(seed)
    t_lvl = np.asarray(test_meta["level"], float)
    r_lvl = np.asarray(train_meta["level"], float)
    unswapped, _ = remove_channel_swaps(np.asarray(train_series), train_labels)
    train_raw = np.asarray(unswapped, dtype=np.float64)

    # 2. ch3 offset of classes 2/6 (train labels only), in MAD units
    tr = interpolate_nan(train_raw) - r_lvl[:, None, None]
    ch3 = tr[:, 3]
    med3 = np.median(ch3, -1)
    offz3 = med3 / (np.median(np.abs(ch3 - med3[:, None]), -1) + 1e-12)
    others = ~np.isin(train_labels, OFFSET_CLASSES)
    ch3_offset = {  # 0 if the train sample has no row of class k (no estimate, no correction)
        k: float(offz3[train_labels == k].mean() - offz3[others].mean())
        if (train_labels == k).any() and others.any()
        else 0.0
        for k in OFFSET_CLASSES
    }
    for k, delta in ch3_offset.items():  # remove it before matching the noise
        sel = train_labels == k
        mad3 = np.median(np.abs(ch3[sel] - med3[sel, None]), -1)
        tr[sel, 3] -= (delta * mad3)[:, None]

    # 3. noise: match median roughness per channel, then the common-mode share
    test_clean = _clean(np.asarray(test_series, np.float64), t_lvl)
    target_rough = _median_roughness(test_clean)
    target_dcorr = _median_dcorr(test_clean)
    sigma = _robust_sigma(tr)
    u = rng.uniform(*U_RANGE, size=sigma.shape)
    t_ind = _t_noise(rng, tr.shape)
    t_com = _t_noise(rng, (len(tr), 1, tr.shape[-1]))
    noise_scale = []
    for c in range(tr.shape[1]):
        base = tr[:, c : c + 1]
        unit = (u * sigma)[:, c : c + 1] * t_ind[:, c : c + 1]
        errs = [abs(_median_roughness(base + s * unit)[0] - target_rough[c]) for s in NOISE_GRID]
        noise_scale.append(float(NOISE_GRID[int(np.argmin(errs))]))
    s = np.asarray(noise_scale)[None, :, None]
    errs = []
    for rho in RHO_GRID:
        noise = s * u * sigma * (np.sqrt(1 - rho) * t_ind + np.sqrt(rho) * t_com)
        errs.append(abs(_median_dcorr(tr + noise) - target_dcorr))
    common_share = float(RHO_GRID[int(np.argmin(errs))])

    # 5. spikes detected in A (robust z > 8 on the level-free, NaN-interpolated series)
    t_int = interpolate_nan(np.asarray(test_series, np.float64)) - t_lvl[:, None, None]
    z = robust_z(t_int)
    hits = z > SPIKE_Z
    spiky_ch = hits.any(-1)
    spiky = spiky_ch.any(1)
    train_rate = float((robust_z(tr) > SPIKE_Z).any((1, 2)).mean())
    spike_rate = max(float(spiky.mean()) - train_rate, 0.0)
    spike_channels = spiky_ch[spiky].sum(1).astype(int).tolist() or [1]
    spike_points = hits[spiky_ch].sum(-1).astype(int).tolist() or [1]
    spike_amp = np.round(z[hits], 3).tolist() or [15.0]

    # 6. NaN gaps: extra rate over train, lengths from train
    t_len, t_n = _gaps(~np.isfinite(np.asarray(test_series)))
    r_len, r_n = _gaps(~np.isfinite(train_raw))
    extra = max(len(t_len) / t_n - len(r_len) / r_n, 0.0)
    lengths, counts = np.unique(r_len, return_counts=True)

    return ShiftV1Params(
        level_range=(float(t_lvl.min()), float(t_lvl.max())),
        noise_scale=noise_scale,
        common_share=common_share,
        spike_rate=spike_rate,
        spike_channels=spike_channels,
        spike_points=spike_points,
        spike_amp=spike_amp,
        extra_gaps_per_ch=float(extra),
        gap_lengths={int(a): int(b) for a, b in zip(lengths, counts, strict=True)} or {1: 1},
        ch3_offset=ch3_offset,
    )


# ------------------------------------------------------------------------------- application


def apply_shift_v1(
    series: np.ndarray, labels: np.ndarray, meta: dict, params: ShiftV1Params, seed: int = 0
) -> tuple[np.ndarray, dict]:
    """Shift a labelled train-side set (e.g. val) with ``params``: (float32 series, new meta)."""
    rng = np.random.default_rng(seed)
    x, _ = remove_channel_swaps(np.asarray(series), labels)
    x = np.asarray(x, dtype=np.float64)
    n, C, L = x.shape
    meta = {k: np.array(v, copy=True) for k, v in meta.items()}

    # 2. remove the class 2/6 ch3 offset
    med = np.nanmedian(x, -1, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), -1, keepdims=True)
    for k, delta in params.ch3_offset.items():
        sel = labels == k
        x[sel, 3] -= delta * mad[sel, 3]

    # 3. heavy-tailed noise with a common-mode part, scaled by each sample-channel's sigma
    sigma = 1.4826 * mad
    u = rng.uniform(*U_RANGE, size=sigma.shape)
    rho = params.common_share
    t = np.sqrt(1 - rho) * _t_noise(rng, x.shape) + np.sqrt(rho) * _t_noise(rng, (n, 1, L))
    x = x + np.asarray(params.noise_scale)[None, :, None] * u * sigma * t

    # 4. level, independent of the class
    new_level = rng.uniform(*params.level_range, size=n)
    x += (new_level - np.asarray(meta["level"], float))[:, None, None]
    meta["level"] = new_level

    # 5. spikes, amplitude in sigma of the noisy channel
    med = np.nanmedian(x, -1)
    sig = _robust_sigma(x)[..., 0]
    for j in np.flatnonzero(rng.random(n) < params.spike_rate):
        n_ch = min(int(rng.choice(params.spike_channels)), C)
        for c in rng.choice(C, n_ch, replace=False):
            pts = rng.choice(L, min(int(rng.choice(params.spike_points)), L), replace=False)
            amp = rng.choice(params.spike_amp, len(pts)) * rng.choice((-1.0, 1.0), len(pts))
            x[j, c, pts] = med[j, c] + amp * sig[j, c]

    # 6. extra NaN gaps with the train gap lengths
    lengths = np.fromiter(params.gap_lengths.keys(), int)
    probs = np.fromiter(params.gap_lengths.values(), float)
    probs /= probs.sum()
    n_gaps = rng.poisson(params.extra_gaps_per_ch, size=(n, C))
    for j, c in zip(*np.nonzero(n_gaps), strict=True):
        for _ in range(n_gaps[j, c]):
            start = int(rng.integers(0, L))
            x[j, c, start : start + int(rng.choice(lengths, p=probs))] = np.nan
    return x.astype(np.float32), meta
