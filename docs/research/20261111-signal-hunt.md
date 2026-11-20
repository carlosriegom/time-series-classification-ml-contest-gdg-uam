# 20261111-signal-hunt — what separates 0 from 3 and 6 from 7, and cheap statistics that capture it

> **Public snapshot.** This note is kept as written during the contest. The scripts, pre-registration,
> diagnostics and tables it cites lived on experiment branches of the private development repository and
> are not included here. The statistics that were adopted have numpy references and parity tests in
> `src/tsclf/features/v2.py`, `tests/test_v2_source.py` and `tests/test_v2_c3.py`.

Experiment `20261111-signal-hunt` (prereg `experiments/prereg/20261111-signal-hunt.md`), step 3 of
PLAN_V2 OT-2. Script: `scripts/signal_hunt.py` (numpy references of every candidate); results:
`experiments/diagnostics/20261111-signal-hunt.json`, `reports/tables/signal_hunt_screen.csv`.
Data: fit rows of `calib_split` (seed 0) with M4's 3 training copies; evaluation on `dev`
(calib rows, shift v1 seeds 101–105). `val_shifted` and `test_demo` were not read.

## 1. Mechanism (clean copy of the fit rows, before any model)

| Probe | 0 vs 3 | 6 vs 7 | Reading |
|---|---|---|---|
| ACF of ch0, every lag 1–64, both sample rates | AUC 0.49–0.53 | 0.49–0.51 | identical linear dynamics (same spectrum) inside each pair |
| Transfer ch0→ch2 (delay 5), ch0→ch3 (leaky integrator): lagged xcorr, 11-tap regression, R² | ≤ 0.53 | ≤ 0.52 | ch2/ch3 are class-independent filters of the source |
| GARCH(1,1) on AR(4) residuals (pooled QML per class, variance targeting) | α 0.00 vs 0.02 | α ≈ 0.01 both | no ARCH in the innovations; residual kurtosis ≈ 0 everywhere |
| Kurtosis of z0 + z1 (source estimate) | **0.84** (per channel 0.74) | 0.50 | class 0 platykurtic (−0.50), class 3 Gaussian (−0.04); 6 and 7 both −0.37 |
| Hilbert envelope CV of z0 + z1 | **0.91** (dev 0.88) | 0.54 | class 3 = Rayleigh envelope; class 0 = near-constant envelope |
| Phase-plane R_cv (MA3 sum, central difference), class medians | 0.80 vs **1.000** | 0.86 vs 0.88 | R_cv = 1 is exactly an exponential env², i.e. a Gaussian narrow-band source |
| ACF of the envelope R at lags 4 / 8 / 16 (medians) | 0.13 / −0.05 / −0.03 vs 0.33 / 0.10 / −0.02 | 0.33 / 0.09 / 0.005 vs 0.36 / 0.13 / 0.025 | class 7 has slower, longer-lived amplitude modulation than 6 |
| CV of window energy of the sum, w = 32; log max/min (medians) | 0.26; 0.83 vs 0.41; 1.35 | 0.40; 1.32 vs 0.44; 1.47 | same reading at the window scale |

**Hypothesis of the generator.** ch0 and ch1 are two observations of one source s with
independent observation noise (corr(z0, z1) 0.57 in 0/3, 0.73 in 6/7; noise ≈ 30–45 % of the
variance), so every higher-order statistic must be computed on **s ≈ z0 + z1**: per-channel
statistics are diluted by the observation noise (kurtosis 0.74 → 0.84 just by summing).
- **0 vs 3:** same spectrum; class 0 is a (quasi-)oscillation with near-constant amplitude
  (source kurtosis ≈ −1 after correcting for the noise, like a sum of two sinusoids), class 3 is
  a Gaussian process with that spectrum (Rayleigh envelope). The separating quantity is the
  **constancy of the envelope**.
- **6 vs 7:** same spectrum, same marginal and same envelope dispersion; class 7 adds a slow
  amplitude modulation (envelope correlation time ~10–30 samples), class 6 does not. The
  separating quantity is the **autocorrelation of the envelope at lags 4–32** (volatility
  clustering of the source, not of the innovations). The effect per statistic is small
  (univariate AUC ≤ 0.60): the gain comes from combining scales.

## 2. Screen: what each family adds on top of M4x5 (pair level, dev)

Base = M4x5 (M4's 53 + kernel `acfsq` lags 2 and 32 of ch0/ch1, 57 features, kernel values).
Per pair: GBM (HistGradientBoosting, seeds 0 and 1, standardised scores averaged) and a
standardised logistic regression (LR), fitted on the fit rows of the pair (3 copies), AUC on dev
rows of the pair. CI95 = paired bootstrap over ORIGINAL calib rows (the 5 copies of a row move
together), 500 resamples. Base GBM AUC: **0v3 0.885, 6v7 0.695** (LR 0.854 / 0.612). Every
family is on the kernel's z of ch0/ch1; "sum" = s = std(z0 + z1). Full table:
`reports/tables/signal_hunt_screen.csv`.

| family | k | 0v3 ΔAUC GBM [CI95] | 0v3 ΔAUC LR | 6v7 ΔAUC GBM [CI95] | 6v7 ΔAUC LR |
|---|---|---|---|---|---|
| `sumvol_abs`: ACF of \|s\|, lags 1,2,4,8,16,32,64 | 7 | +0.036 [+0.029, +0.043] | +0.044 | **+0.054 [+0.041, +0.066]** | +0.016 |
| `envacf_sum`: ACF of the phase-plane envelope R, lags 2–64 | 6 | **+0.050 [+0.042, +0.058]** | +0.050 | +0.040 [+0.028, +0.051] | +0.012 |
| `acfsq_sum7`: ACF of s², lags 1,2,4,8,16,32,64 | 7 | +0.032 [+0.025, +0.038] | +0.032 | **+0.055 [+0.044, +0.066]** | +0.019 |
| `sumvol_sq_ma3`: ACF of MA3(s)², lags 2–64 | 6 | +0.028 [+0.022, +0.035] | +0.019 | +0.050 [+0.038, +0.062] | +0.022 |
| `volwin_sum`: CV of window energy of s (w 8/16/32) + log max/min | 4 | +0.035 [+0.028, +0.042] | +0.042 | +0.024 [+0.014, +0.032] | +0.017 |
| `volwin`: same for ch0, ch1 and s | 12 | +0.036 [+0.029, +0.044] | +0.043 | +0.021 [+0.011, +0.031] | +0.018 |
| `acfabs`: ACF of \|z\| per channel, 6 lags | 12 | +0.017 [+0.011, +0.022] | +0.021 | +0.033 [+0.023, +0.044] | +0.008 |
| `env_sum_w3`: phase-plane env_ratio, R_cv of MA3(s) | 2 | +0.041 [+0.034, +0.048] | **+0.060** | +0.002 [−0.004, +0.008] | +0.002 |
| `env_sum_w1` (no smoothing) | 2 | +0.031 [+0.025, +0.037] | +0.047 | +0.010 [+0.004, +0.016] | +0.009 |
| `trev_sum`: trev of s, lags 1,2,3,4,6,8 | 6 | +0.002 [−0.000, +0.004] | +0.000 | +0.030 [+0.020, +0.041] | +0.002 |
| `env_sum_w5` | 2 | +0.030 [+0.023, +0.037] | +0.045 | +0.001 [−0.007, +0.008] | +0.002 |
| `xvol`: corr(z0², z1²) lags 0, ±2, ±8; corr(\|z0\|, \|z1\|) | 6 | +0.019 [+0.013, +0.024] | +0.029 | +0.012 [+0.005, +0.019] | +0.012 |
| `sumvol_sq3`: ACF of s², lags 2, 8, 32 only | 3 | +0.014 [+0.010, +0.019] | +0.018 | +0.016 [+0.008, +0.024] | +0.007 |
| `env_ch_w3`: phase plane per channel | 4 | +0.020 [+0.014, +0.026] | +0.035 | +0.004 [−0.003, +0.009] | +0.000 |
| `kurt_sum`: kurtosis of s, co-kurtosis | 2 | +0.015 [+0.009, +0.019] | +0.028 | +0.004 [−0.002, +0.010] | +0.014 |
| `acf_extra` (control): ACF lags 5–128 | 14 | +0.005 [+0.002, +0.008] | +0.000 | +0.009 [−0.001, +0.018] | −0.000 |
| `qshape`: quantile kurtosis/skew | 4 | +0.004 [+0.001, +0.007] | +0.008 | +0.005 [−0.001, +0.011] | +0.001 |
| `band`: FFT band fractions | 12 | +0.002 [−0.000, +0.004] | +0.001 | +0.005 [−0.002, +0.011] | +0.000 |
| `xcorr`: lagged ch0–ch1 | 6 | +0.001 [−0.002, +0.002] | +0.001 | +0.006 [+0.000, +0.010] | +0.005 |
| `extrema`: extrema rate, level crossings, run length | 8 | +0.003 [+0.001, +0.005] | +0.008 | +0.003 [−0.002, +0.008] | +0.003 |
| `dacfsq` / `dacfabs`: volatility clustering of increments | 10 | +0.002 / +0.003 | | +0.004 / +0.002 (CI ∋ 0) | |
| `dcorr` (control), `arres` (AR(2) residual kurtosis, ARCH), `vr`, `pacf4`, `dacf` (control) | | ≤ +0.001 | | ≤ +0.005 (CI ∋ 0) | |

Readings:
- **Every winner is a statistic of the source s = z0 + z1**, not of a single channel: the same
  statistic per channel adds about half (`acfabs` per channel 6v7 +0.033 vs `sumvol_abs` +0.054;
  `env_ch_w3` 0v3 +0.020 vs `env_sum_w3` +0.041; `volwin` with 12 columns = `volwin_sum` with 4).
- **0v3 = envelope constancy** (`env_sum_w3`: 2 columns, +0.041, and the best LR gain, i.e. it
  is almost linear); **6v7 = volatility clustering of the source over several lags**
  (`acfsq_sum7`, `sumvol_abs`; the 3-lag version 2/8/32 gives only a third: the lags 1, 4, 16
  and 64 carry most of it) **plus its time asymmetry** (`trev_sum` +0.030, only non-linearly:
  LR +0.002).
- **Dead** (CI ∋ 0 or < +0.005 on both pairs): volatility of increments, AR residuals / ARCH,
  PACF, variance ratios, ACF at other lags, lagged and difference cross-correlations, band
  powers, extrema and level crossings, quantile shape. Consistent with the mechanism: no
  conditional heteroskedasticity in the innovations, no linear-dynamics difference.

## 3. Selection and the 8-class check

**Greedy** (pair level, GBM, objective = ΔAUC 0v3 + ΔAUC 6v7, cap 12 columns; restricted to
the 7 strongest families for the time-box, see prereg amendments): step 1 `sumvol_abs`
(0v3 0.921, 6v7 0.749), step 2 `env_sum_w3` (0v3 0.937, 6v7 0.755); nothing else fits the
12-column cap. Final set vs M4x5, 1000 cluster-bootstrap resamples: **0v3 GBM +0.052 [+0.044,
+0.060]** (0.885 → 0.937; LR +0.068 [+0.059, +0.077]), **6v7 GBM +0.060 [+0.047, +0.072]**
(0.695 → 0.755; LR +0.017 [+0.007, +0.028]).

**8-class check** (what matters for the Score): the delivered recipe (`train_v2.fit_mlp`, MLP
1×64, M4's 3 training copies, `dev_report` with cross-fitted decision biases), base M4x5 vs
M4x5 + the new columns, same seeds 0, 1, 2. Latency held at M4's priced 26.6 µs, so this is
the quality factor Q only (the latency cost is in §5). `experiments/diagnostics/20261111-signal-hunt.json`
→ `mlp8`.

| set (added to M4x5) | extra cols | Q (mean of 3) | Q ratio, mean (per seed) | score_hat @ 26.6 µs | AUC 0v3 | AUC 6v7 | a_k (classes 0–7) |
|---|---|---|---|---|---|---|---|
| — (base M4x5) | 0 | 0.3915 | — | 207.9 | 0.879 | 0.678 | 0.70 0.98 0.91 0.71 0.93 0.93 0.54 0.56 |
| **C** `env_sum_w3` + `volwin_sum` (cheapest) | 6 | 0.4487 | ×1.146 (1.167, 1.129, 1.142) | 238.3 | 0.933 | 0.701 | 0.75 0.98 0.91 0.81 0.93 0.93 0.56 0.59 |
| **A** `sumvol_abs` + `env_sum_w3` (= greedy) | 9 | 0.4635 | ×1.184 (1.192, 1.162, 1.198) | 246.2 | 0.934 | 0.731 | 0.74 0.98 0.91 0.80 0.94 0.93 0.58 0.63 |
| **E** `acfsq_sum7` + `env_sum_w3` (acfsq on a virtual channel) | 9 | 0.4620 | ×1.180 (1.188, 1.166, 1.186) | 245.4 | 0.933 | 0.726 | 0.75 0.98 0.91 0.80 0.93 0.93 0.60 0.60 |
| **H** A + `volwin_sum` + `trev_sum2` (lags 1, 2) | 15 | 0.4823 | ×1.232 (1.258, 1.216, 1.222) | 256.2 | 0.935 | 0.731 | 0.75 0.98 0.91 0.81 0.95 0.95 0.59 0.63 |
| **B** A + `volwin_sum` + `trev_sum` (6 lags) | 19 | 0.4840 | ×1.236 (1.267, 1.198, 1.244) | 257.0 | 0.936 | 0.738 | 0.75 0.98 0.91 0.80 0.96 0.95 0.60 0.63 |

Every seed of every set is above its paired base (smallest ratio ×1.129); the seed spread of the
ratio is ±0.02, the effects are ×1.15–1.24. The base reproduces the coordinator's M4x5 (seed 0
Q 0.3892, AUC 6v7 0.677). Gains land where the Score lives: a_3 0.71 → 0.81, a_6 0.54 → 0.59,
a_7 0.56 → 0.63, and with `trev` of the sum also a_4/a_5 0.93 → 0.95 (time asymmetry of the
source is the 4/5 mechanism too). Two lags of `trev` on the sum (H) give the same as six (B).

**Follow-up (coordinator's question, same protocol, seeds 0/1/2): does V5 still help on top of
H?** V5 = M4 + per-channel `acfsq` at lags 1, 2, 3, 4, 6, 12, 16, 24, 32, 48, 64 (75 features,
`configs/features_v2_m4v5.json`). H(E) = `acfsq_sum7` + `env_sum_w3` + `volwin_sum` +
`trev_sum2` (15 columns: acfsq of s instead of the ACF of |s|).

| arm | Q (mean of 3) | ratio vs its base (per seed) | AUC 0v3 | AUC 6v7 |
|---|---|---|---|---|
| M4 | 0.3741 | — | 0.873 | 0.661 |
| V5 | 0.4250 | — | 0.901 | 0.713 |
| **M4 + E** (`acfsq_sum7` + `env_sum_w3`, 9 cols) | 0.4631 | ×1.238 (1.229, 1.275, 1.210) | 0.934 | 0.724 |
| **M4 + H(E)** (15 cols) | **0.4825** | ×1.290 (1.279, 1.331, 1.261) | 0.937 | 0.734 |
| V5 + H(E) (37 cols over M4) | 0.4877 | ×1.147 (1.161, 1.132, 1.150) | 0.938 | 0.740 |

V5 + H(E) vs M4 + H(E): +1.1 % in Q, per seed +0.001, −0.003, +0.018, so not distinguishable
from zero, for 22 more columns (≈ 1 µs local ≈ −3.6 % of Score). Once the source statistics
are in, the per-channel `acfsq` sweep is redundant.

## 4. Recommendation

Implement in the kernel, in this order (each step is a separate A/B; numbers are dev Q at equal
latency, cost = estimate of §5, 1 µs local ≈ 3.6 % of Score):

1. **Virtual channel `s01`** = (z0 + z1) / sqrt(2 + 2 rho), built once (fused with `corr` (0,1)),
   plus **`volwin` on `s01`** (4 outputs, fused) and the **phase-plane envelope** of MA3(`s01`)
   (`env_ratio`, `R_cv`, new primitive, 2 passes). Set C: **Q ×1.146**, ≈ 0.3 µs local
   (−1 %). Net ≈ **+13 % Score**. Mostly 0v3 (AUC 0.879 → 0.933, a_3 +0.10).
2. **ACF of |s01|** at lags 1, 2, 4, 8, 16, 32, 64 (new op `acfabs`; or, with no new op,
   **`acfsq` on `s01`** at the same lags: set E is within noise of A). Set A/E: Q ×1.18
   (+3 % over C, 6v7 0.70 → 0.73), ≈ +0.35 µs.
3. **`trev` on `s01`** at lags 1 and 2 (existing op on the virtual channel). Set H: Q ×1.232
   (+4 % over A; also lifts 4/5), ≈ +0.26 µs.

All three: Q ×1.23 for ≈ 1.0 µs local (≈ 2 µs Colab, −3.6 %) → expected **score_hat ×1.19**
on dev (≈ 197 → ≈ 235 at the val_shifted scale, if the dev ratio transfers). The `acfsq` lag
sweep per channel (coordinator, ×1.034) is likely superseded by step 2 (same statistic, on the
source instead of each noisy channel); re-check it on top of H before shipping both.

Not worth implementing (dead on both pairs): volatility of increments (`dacfsq`, `dacfabs`),
AR / GARCH residual statistics, PACF, variance ratios, ACF at other level lags, lagged or
difference cross-correlations, FFT band powers, extrema / level crossings, quantile shape.

**Caveats.** (1) dev is built with our own shift model (the training copies too, other seeds):
confirm with the paired `val_shifted` protocol and the single declared `test_demo` sanity
check. The sum is the natural defence against the test noise (independent per channel, common
share 5 %), and dev already contains t(3) noise, spikes and NaN gaps. (2) Third-order
statistics (`trev`) are spike-sensitive: they rely on `fill`'s despike, as `trev3` does today.
(3) Latency numbers are estimates from `latency_prices.md`, not measurements; the Colab A/B
decides. (4) The family list and the greedy were chosen on dev; with effects of ×1.15–1.24 and
a seed spread of ±0.02 the selection optimism is small but not zero. (5) MLP and hyper-parameters
unchanged (1×64): wider inputs might want H re-tuned.

## 5. Cost in passes over the series (estimates; the kernel owner prices them)

Reference prices (the latency price list (internal note, not included), M3 local; Colab ≈ ×2; 1 µs local ≈ 3.6 % of
Score at the current latency): ACF ≈ 0.05 µs per lag and channel; `acfsq8` 2 channels 0.08;
`trev3` 2 channels 0.26; MLP ≈ +0.006 µs per input column at H = 64.

| statistic | passes over L = 256 | existing op? | estimated local µs |
|---|---|---|---|
| s = (z0 + z1) / sqrt(2 + 2 rho) | 1 (fusable with `corr` (0,1), which already reads z0 and z1) | no: needs a virtual channel | ≈ 0.05 |
| `volwin_sum` (window sums of s² at w = 8, aggregated to 16, 32) | 0 extra (fused with building s) | no | ≈ 0.03 |
| `acfsq_sum` / `sumvol_abs`, per lag | 1 per lag on a stored s² − 1 or \|s\| − mean | **`acfsq` on a virtual channel s**; \|s\| needs a new op `acfabs` | ≈ 0.05 per lag (7 lags ≈ 0.35) |
| `env_sum_w3` (env_ratio, R_cv) | 2 (MA3 + central difference + their moments; then R, √R, R²) | no | ≈ 0.15–0.25 (256 sqrt) |
| `envacf_sum`, per lag | 1 per lag on stored R | no (ACF of a stored buffer) | ≈ 0.05 per lag |
| `trev_sum`, per lag | 1 per lag | **`trev` on a virtual channel s** | ≈ 0.13 per lag; lags 1, 2 suffice (set H = B) ≈ 0.26 |

Generator change that makes most of this cheap: let `ch` accept a **virtual channel `"s01"`**
(= standardised z0 + z1, built once per call into a spare row of `buf`/`dz`). Then `acfsq`,
`trev`, `moments` and `acf` on `"s01"` are existing code paths; only `acfabs` (ACF of |x| − mean)
and the phase-plane envelope are new primitives.

## 6. Numpy reference of the recommended NEW statistics

Kernel conventions: `z0`, `z1` = cleaned (`fill`), z-normalised ch0/ch1 (mean 0, population sd 1,
L = 256). All statistics only see z, so they are invariant to scale, offset and `level`. The
script versions (`scripts/signal_hunt.py`: `_std`, `_acfn`, `_ma`, `phase_plane`,
`fam_sum_vol`, `fam_envacf`, `fam_volwin_sum`) are the batch equivalents used in the screen.

```python
import numpy as np

TINY = 1e-12


def source(z0, z1):
    """Standardised source estimate s = (z0 + z1) / sd(z0 + z1).

    mean(z0 + z1) = 0 exactly and var = 2 + 2 rho, rho = sum(z0 z1) / L (M4's corr(0, 1)), so in
    the kernel s needs no extra moment pass: s_t = (z0_t + z1_t) / sqrt(2 + 2 rho)."""
    s = z0 + z1
    s = s - s.mean()
    sd = np.sqrt((s * s).mean())
    return s / sd if sd > TINY else np.zeros_like(s)


def acfsq_sum(z0, z1, lags=(2, 8, 32)):
    """Kernel `acfsq` on the virtual channel s: q = s^2 - 1,
    sum_{t < L-k} q_t q_{t+k} / (L (mean(s^4) - 1)), one output per lag."""
    s = source(z0, z1)
    L = len(s)
    q = s * s - 1.0
    den = L * max((s**4).mean() - 1.0, TINY)
    return [float((q[: L - k] * q[k:]).sum() / den) for k in lags]


def acfabs_sum(z0, z1, lags=(1, 2, 4, 8, 16, 32, 64)):
    """ACF of |s| (more robust to heavy tails than s^2): a = |s| - mean|s|,
    sum_{t < L-k} a_t a_{t+k} / sum a_t^2."""
    a = np.abs(source(z0, z1))
    a = a - a.mean()
    den = max((a * a).sum(), TINY)
    return [float((a[:-k] * a[k:]).sum() / den) for k in lags]


def trev_sum(z0, z1, lags=(1, 2, 3, 4, 6, 8)):
    """Kernel `trev` on the virtual channel s: d = s_{t+k} - s_t, mean(d^3) / mean(d^2)^1.5."""
    s = source(z0, z1)
    out = []
    for k in lags:
        d = s[k:] - s[:-k]
        out.append(float((d**3).mean() / max((d**2).mean(), TINY) ** 1.5))
    return out


def _envelope_sq(z0, z1, w=3):
    """Phase-plane squared envelope of the MA_w-smoothed source, without an FFT.

    m = MA_w(s) ('valid'); u = std(m_t); v = std(m_{t+1} - m_{t-1}) (a central difference is in
    quadrature with a narrow-band oscillation); R_t = u_t^2 + v_t^2 (mean(R) = 2)."""
    s = source(z0, z1)
    m = np.convolve(s, np.ones(w) / w, mode="valid")
    u, v = m[1:-1], m[2:] - m[:-2]
    u = (u - u.mean()) / max(u.std(), TINY)
    v = (v - v.mean()) / max(v.std(), TINY)
    return u * u + v * v


def env_phase_plane(z0, z1, w=3):
    """[env_ratio, r_cv]: env_ratio = mean(sqrt R) / sqrt(mean R) (constant envelope -> 1,
    Rayleigh -> sqrt(pi)/2 = 0.886); r_cv = sd(R) / mean(R) (constant -> 0, Rayleigh -> 1)."""
    R = _envelope_sq(z0, z1, w)
    mr = max(R.mean(), TINY)
    return [float(np.sqrt(R).mean() / np.sqrt(mr)), float(R.std() / mr)]


def env_acf(z0, z1, w=3, lags=(2, 4, 8, 16, 32, 64)):
    """ACF of the envelope R (volatility clustering of the source without the 2f carrier that
    s^2 has): sum_{t < n-k} r_t r_{t+k} / sum r_t^2 with r = R - mean(R)."""
    R = _envelope_sq(z0, z1, w)
    r = R - R.mean()
    den = max((r * r).sum(), TINY)
    return [float((r[:-k] * r[k:]).sum() / den) for k in lags]


def volwin_sum(z0, z1, ws=(8, 16, 32)):
    """CV of the non-overlapping window means of s^2 for each w, and log(max / min) of the last
    w. Fusable with the pass that builds s (w = 8 sums aggregate to 16 and 32)."""
    s = source(z0, z1)
    out = []
    for w in ws:
        e = (s[: len(s) // w * w].reshape(-1, w) ** 2).mean(-1)
        out.append(float(e.std() / max(e.mean(), TINY)))
    out.append(float(np.log((e.max() + 1e-3) / (e.min() + 1e-3))))
    return out
```
