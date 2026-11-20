# 20261111-signal-hunt-2 — what is left on top of V6

> **Public snapshot.** This note is kept as written during the contest. The scripts, pre-registration,
> diagnostics and tables it cites lived on experiment branches of the private development repository and
> are not included here. The statistics that were adopted have numpy references and parity tests in
> `src/tsclf/features/v2.py`, `tests/test_v2_source.py` and `tests/test_v2_c3.py`.

Round 2 of `20261111-signal-hunt` (round 1: `docs/research/20261111-signal-hunt.md` on branch
`exp/20261111-signal-hunt`). Prereg `experiments/prereg/20261111-signal-hunt-2.md`; script
`scripts/signal_hunt.py` (`residual`, `screen --base`, `mlp8 --base`); results
`experiments/diagnostics/20261111-signal-hunt-2.json`, `reports/tables/20261111-signal-hunt-2_screen.csv`.
Base: V6 = `configs/features_v2_m4h.json` (68 features, kernel values). Fit rows → dev only.

## 1. Residual: what the teacher sees and V6 does not (fit rows, clean copy)

Partial Spearman correlation of each statistic with the teacher margin, given the cross-fitted
V6 margin and the label:
- **0v3** (teacher vs V6 rank correlation 0.91): the envelope ACF at lags 2–8 (`envacf_sum`,
  partial ρ +0.18 to +0.21). Nothing else above 0.11.
- **6v7** (teacher vs V6 rank correlation only 0.59): envelope ACF at lag 8 (+0.12) and
  window-energy CV at w = 16–32 (+0.10 to +0.12). These were the leads; the pair screen then
  found the big one (third-order cumulants), which was not in the residual battery.

## 2. Mechanism found in round 2: third-order structure of the source (6 vs 7)

c3(k) = mean(s_t² s_{t+k}) of s = std(z0 + z1) (clean copy, class medians): classes 0 and 3
have c3 ≈ 0 at every lag (symmetric source); 6 and 7 have a negative c3 (asymmetric
waveform). **Class 6's c3 extends to longer lags** (sr 1: −0.056 / −0.047 at k = −4 / +4 vs
−0.019 / −0.020 for class 7; sr 2: the same at k ≈ ±4–8, i.e. the same physical time). Same
spectrum, same envelope statistics, different third-order (bispectral) structure. Per
statistic the effect is small (univariate AUC ≤ 0.57); combined with `sample_rate` in the MLP
it is the largest gain left. The per-channel version (`c3_ch`, 12 columns) gives about 0.7× the
sum version (6 columns): it is again a property of the source.

## 3. Pair screen on top of V6 (GBM ΔAUC, CI95 cluster bootstrap; base 0v3 0.940, 6v7 0.761)

| family | k | 0v3 | 6v7 |
|---|---|---|---|
| `c3_sum_wide`: c3 of s at k = 0, ±3, ±6, ±8, ±16 | 9 | +0.001 | **+0.076 [+0.061, +0.091]** |
| `c3_sum`: c3 of s at k = ±1, ±2, ±4 | 6 | +0.000 | **+0.058 [+0.045, +0.071]** |
| `c3_ch`: c3 per channel | 12 | −0.000 | +0.041 [+0.028, +0.052] |
| `envtrev`: trev of the envelope R, lags 1–16 | 5 | −0.000 | +0.023 [+0.014, +0.033] |
| `trev_sum_more`: trev of s at 3, 4, 6, 8 | 4 | +0.000 | +0.014 [+0.006, +0.022] |
| `envacf_sum`: ACF of the envelope R, lags 2–64 | 6 | **+0.011 [+0.007, +0.014]** | +0.008 [+0.001, +0.015] |
| `acfsq_sum_more` (s² at 3, 6, 12, 24, 48) | 5 | +0.002 | +0.008 [+0.001, +0.015] |
| `sumvol_abs` (ACF of \|s\|) | 7 | +0.001 | +0.007 [+0.001, +0.013] |
| `volwin_more` (w 4, 64, 128, overlapping) | 5 | +0.004 | +0.002 (CI ∋ 0) |
| dead: `ifreq` (instantaneous frequency), `envq` (envelope quantiles), `env_w57`, `noise` (envelope / volatility of z0 − z1), `envrel` (ch0–ch1 envelope relation), `xvol`, `acfabs` | | ≤ +0.003 | ≤ +0.003 (CI ∋ 0) |

## 4. 8-class check (decides): MLP 1×64, recipe of `train_v2`, seeds 0/1/2, Q at equal latency

Base V6 on these 3 seeds: Q 0.4878 (0.4809, 0.4912, 0.4912), AUC 6v7 0.740, 0v3 0.938.

| arm (added to V6) | extra cols | Q (mean) | ratio vs V6 (per seed) | AUC 0v3 | AUC 6v7 | a_k (0–7) |
|---|---|---|---|---|---|---|
| — (V6) | 0 | 0.4878 | — | 0.938 | 0.740 | 0.76 0.98 0.91 0.82 0.95 0.95 0.59 0.64 |
| `envacf_sum` | 6 | 0.4996 | ×1.024 (1.025, 1.019, 1.028) | 0.947 | 0.739 | 0.77 0.99 0.91 0.85 0.96 0.95 0.58 0.64 |
| `c3_sum` (±1, ±2, ±4) | 6 | 0.5211 | ×1.068 (1.066, 1.072, 1.066) | 0.936 | **0.802** | 0.75 0.98 0.91 0.81 0.96 0.95 0.66 0.67 |
| **`c3_sum` + `envacf_sum`** | 12 | **0.5456** | **×1.119 (1.131, 1.113, 1.112)** | 0.946 | 0.802 | 0.76 0.99 0.92 0.83 0.96 0.96 0.66 0.69 |
| `c3_sum` + `c3_sum_wide` + `envacf_sum` | 21 | 0.5519 | ×1.132 (1.153, 1.119, 1.122) | 0.946 | 0.815 | 0.75 0.99 0.92 0.86 0.96 0.95 0.68 0.68 |
| `c3_sum` + `envacf_sum` + `envtrev` | 17 | 0.5441 | ×1.116 (1.133, 1.102, 1.111) | 0.945 | 0.810 | 0.76 0.99 0.91 0.84 0.96 0.95 0.68 0.67 |
| minimal: c3 at ±2, ±4 + envacf at 2, 4, 8 | 7 | 0.5242 | ×1.075 (1.086, 1.073, 1.065) | 0.944 | 0.793 | 0.76 0.98 0.91 0.83 0.95 0.95 0.65 0.66 |
| `trev_sum_more` (trev of s at 3, 4, 6, 8) | 4 | 0.4852 | ×0.995 (1.011, 1.003, 0.971) | 0.935 | 0.739 | |
| `volwin` per channel (ch0, ch1, s) | 12 | 0.4797 | ×0.983 (0.989, 0.985, 0.977) | 0.937 | 0.730 | |

`c3` (6v7) and `envacf` (0v3) add up; wider c3 lags add +1.2 % for 9 more columns; `envtrev` and
more `trev` lags add nothing in the 8-class model. With c3 the MLP reaches the teacher's 6v7
AUC on dev (0.80–0.82 vs 0.82).

## 5. Recommendation

**V7 = V6 + `c3` on `s01` at k = ±1, ±2, ±4 + `envacf` on the `s01` envelope at lags 2, 4, 8,
16, 32, 64 (80 features).** Q ×1.119 on dev (every seed ≥ ×1.112), a_6 0.59 → 0.66,
a_7 0.64 → 0.69, a_3 0.82 → 0.83. Estimated cost ≈ 0.6–0.7 µs local (12 product passes over
the stored s and R + 12 MLP inputs) ≈ −2.4 % → **net ≈ +9 % score_hat**. Two new kernel ops
(neither is expressible with `acf`/`acfsq`/`trev`/`moments`/`volwin`/`env`):
- `c3` (`{"op": "c3", "ch": ["s01"], "lags": [-4, -2, -1, 1, 2, 4]}`): s² is already formed
  by `acfsq` on `s01`, so each lag is one multiply-accumulate pass;
- `envacf` (`{"op": "envacf", "ch": ["s01"], "lags": [2, 4, 8, 16, 32, 64]}`): needs the
  `env` op to keep its R buffer (n = L − 4 values), then an ACF over it.
Cheaper fallback: c3 at ±2, ±4 + envacf at 2, 4, 8 (7 columns, ≈ 0.4 µs): Q ×1.075.
Not worth it: wider c3 lags (+1.2 % for ≈ +0.5 µs), `envtrev`, more `trev` lags, per-channel
`volwin`, envelope quantiles, instantaneous frequency, anything on the noise z0 − z1, the
ch0/ch1 envelope relation.

Caveats: dev uses our own shift model; c3 is a third-order statistic (spike-sensitive, relies on
`fill`'s despike, as `trev` does) — confirm on paired `val_shifted` and with the Colab A/B; the
latency figures are estimates.

## 6. Numpy reference (per sample; batch versions `fam_c3_sum`, `fam_envacf` in the script)

```python
import numpy as np

TINY = 1e-12


def source(z0, z1):
    """s01 = (z0 + z1) standardised (population sd)."""
    s = z0 + z1
    s = s - s.mean()
    sd = np.sqrt((s * s).mean())
    return s / sd if sd > TINY else np.zeros_like(s)


def c3(z0, z1, lags=(-4, -2, -1, 1, 2, 4)):
    """Third-order cumulants of the source: mean over the overlap of s_t^2 s_{t+k}
    (divisor L - |k|)."""
    s = source(z0, z1)
    L = len(s)
    out = []
    for k in lags:
        a = s[max(0, -k) : L - max(0, k)]
        b = s[max(0, k) : L - max(0, -k)]
        out.append(float((a * a * b).mean()))
    return out


def envacf(z0, z1, lags=(2, 4, 8, 16, 32, 64), w=3):
    """ACF of the phase-plane squared envelope R of MA_w(s) (the `env` op's R):
    m = MA_w(s) 'valid'; u = std(m[1:-1]); v = std(m[2:] - m[:-2]); R = u^2 + v^2;
    r = R - mean(R); sum_{t < n-k} r_t r_{t+k} / sum r_t^2."""
    s = source(z0, z1)
    m = np.convolve(s, np.ones(w) / w, mode="valid")
    u, v = m[1:-1], m[2:] - m[:-2]
    u = (u - u.mean()) / max(u.std(), TINY)
    v = (v - v.mean()) / max(v.std(), TINY)
    r = u * u + v * v
    r = r - r.mean()
    den = max((r * r).sum(), TINY)
    return [float((r[:-k] * r[k:]).sum() / den) for k in lags]
```
