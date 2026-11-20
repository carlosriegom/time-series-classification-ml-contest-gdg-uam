# 20261112-alt-signal-hunt-3 — third-order statistics on top of V7e (6 vs 7)

> **Public snapshot.** This note is kept as written during the contest. Its script
> (`scripts/alt_signal_hunt3.py`) is not included in this snapshot; its results are in
> `experiments/diagnostics/20261112-alt-signal-hunt-3.json`. No statistic from this round was adopted.

Round 3 of the signal hunt (rounds 1–2: `docs/research/20261111-signal-hunt-2.md`). Base = the
delivered **V7e** (60 features, `configs/features_v2_v7e.json`, MLP 1×64). Script
`scripts/alt_signal_hunt3.py` (`prep`, `mech`, `mech2`, `screen`, `mlp8`, `collect`, `refs`);
results `experiments/diagnostics/20261112-alt-signal-hunt-3.json`. Fit rows → dev only
(val_shifted and test_demo never read). Candidates are computed on the z of `fill_fast`-cleaned
ch0/ch1, which reproduces V7e's own `c3` columns to 4e-8 (float32 rounding) on every copy and on
dev. Notation: s = s01 = std(z0 + z1); c3(k) = mean(s_t² s_{t+k}); m3(j, k) = mean(s_t s_{t+j}
s_{t+k}) (0 < j < k). A "mixed-sign" moment mean(s_{t−j} s_t s_{t+k}) is m3(j, j + k) up to edge
terms, so the positive grid covers it.

## 1. Mechanism (clean copy, ≈ 6 000 rows per class and sample rate; `mech`, `mech2`)

Classes 0 and 3: every third-order moment is 0 within ±0.005 (symmetric source). Classes 6 and 7
(sr 1; at sr 2 the same pattern at doubled lags, i.e. the same physical time):

| statistic | class 6 | class 7 | (6 − 7) / SE |
|---|---|---|---|
| c3(0) = skew(s) | −0.041 | −0.046 | +0.6 |
| c3(+2) / c3(−2) | −0.077 / −0.067 | −0.045 / −0.046 | −6.3 / −4.2 |
| c3(+4) / c3(−4) | −0.052 / −0.045 | −0.022 / −0.022 | −8.2 / −6.3 |
| c3(+8 … +16) | +0.005 … +0.019 (sign change at \|k\| ≈ 7) | +0.008 … +0.007 | −0.7 … +3.6 |
| skew of MA3 / MA5 / MA9 of s | −0.083 / −0.127 / −0.130 | −0.059 / −0.069 / −0.059 | −3.3 / −7.4 / −8.4 |
| skew(s_t − s_{t−1}) (≈ `trev` lag 1, already in V7e) | −0.059 | +0.004 | −15.8 |
| sign-robust c3: mean(s_t² sign(s_{t+k})), k = +2 / +4 | −0.046 / −0.045 | −0.019 / −0.008 | −11.6 / −12.4 |
| envelope skew, leverage mean(s_t R_{t+k}), peak/trough asymmetry | small (\|z\| ≤ 9) | | |

`mech2` adds the second-order reference (sr 1, k = 1, 2, 3, 4, 6): ρ_s(k) = 0.81, 0.53, 0.25,
0.05, ±0.09 (identical for 6 and 7); c3(k)/c3(0) class 7 = 1.04, 0.99, 0.75, 0.49, 0.00
(symmetric in k); class 6 = 1.48, 1.87, 1.64, 1.27, 0.43 (k > 0) and 1.33, 1.63, 1.51, 1.09, 0.15
(k < 0), negative beyond |k| ≈ 7. At sr 2 everything moves to doubled lags (class 6 peaks at
k = +4 with 1.66; class 7 stays ≈ 1 up to k = 4).

Reading (hypothesis, consistent with every row above):
- **The third-order structure is slower than the second-order one in both classes.** For a static
  quadratic distortion of a Gaussian process, s = x + γ(x² − 1), c3(k)/c3(0) ≈ (ρ² + 2ρ)/3
  (< 1 for ρ < 1): 0.76, 0.45, 0.18 at k = 1, 2, 3 here. Both classes exceed that, so the
  skewness is not a pointwise distortion of the oscillation; it behaves like a slower component
  coupled to the oscillation's power, c3(k) ≈ cov(power_t, s_{t+k}) (large swings go with a low
  level).
- **Class 7: instantaneous, symmetric, short coupling.** c3(k)/c3(0) flat at ≈ 1 to |k| = 2,
  zero by |k| ≈ 6 (sr 1), c3(+k) = c3(−k), increments unskewed (time-reversible).
- **Class 6: delayed, time-asymmetric, longer and oscillating coupling.** c3 peaks at |k| = 2
  (sr 1), |c3(+k)| > |c3(−k)| (power now → low level later), sign change at |k| ≈ 7, positive lobe
  at k ≈ 12–16; increments skewed (time-irreversible). Because the coupled component is slow,
  smoothing concentrates the asymmetry: the skewness of MA9(s) is 3× that of s.
- This matches "same spectrum, same envelope dispersion, c3 negative in both, class 6 extending to
  longer lags": second-order and envelope statistics are blind to it, and V7e's diagonal c3 at
  |k| ≤ 4 sees one slice. What is missing is the **off-diagonal third-order structure (the
  bispectrum away from its diagonal) out to lags ≈ 16** (§3).

## 2. Pair screen on top of V7e (GBM ΔAUC on dev, CI95 cluster bootstrap over original rows, 500 resamples)

Base V7e (cached columns, 3 copies): GBM AUC 6v7 0.815, 0v3 0.950. `c3_base` (V7e's own c3
recomputed) gives exactly +0.000, which is the parity control.

| family | definition (all on s) | k | ΔAUC 6v7 [CI95] | ΔAUC 0v3 |
|---|---|---|---|---|
| `m3_all` | m3 at (1,2) (1,3) (2,3) (1,4) (2,4) (3,4) (2,6) (3,6) (4,6) (4,8) (2,8) (6,8) (8,16) (4,12) | 14 | **+0.029 [+0.019, +0.039]** | +0.000 |
| `m3_long` | m3 at (2,6) (3,6) (4,8) (8,16) (4,12) (2,8) | 6 | +0.025 [+0.015, +0.035] | +0.000 |
| `c3_wide` | c3 at 0, ±3, ±6, ±8, ±16 | 9 | +0.025 [+0.016, +0.034] | +0.000 |
| `mac5` | c3 of std(MA5(s)) at 0, ±4, ±8 | 5 | +0.023 [+0.014, +0.031] | −0.000 |
| `skewlf` | skewness of MA5, MA9, MA17 of s | 3 | +0.021 [+0.013, +0.029] | −0.001 |
| `lev` / `lev3` | mean(s_t Rz_{t+k}): k = ±16, ±8, ±4, ±2, 0 / k = −16, −8, −4 | 9 / 3 | +0.021 / +0.017 | −0.000 |
| `mac3` | c3 of std(MA3(s)) at 0, ±2, ±4, ±8 | 7 | +0.021 [+0.012, +0.028] | +0.000 |
| `rc3` / `rc3b` | mean(s_t² sign(s_{t+k})) | 8 / 6 | +0.019 / +0.016 | +0.001 |
| `m3_a` | m3 at (1,2) (1,3) (2,3) (1,4) (2,4) (2,6) (3,6) (4,8) | 8 | +0.019 [+0.012, +0.026] | +0.001 |
| `skew` | skewness of s, MA3, MA5, MA9 | 4 | +0.010 [+0.005, +0.015] | +0.001 |
| `dc3` / `dc3b` | c3 of std(diff s) | 5 / 3 | +0.009 / +0.005 | +0.000 |
| `m3_short` | m3 at (1,2) (1,3) (2,3) (2,4) | 4 | +0.006 [+0.001, +0.011] | −0.000 |
| dead: `envskew` (skew of R and √R), `peaks` (mean at local max + min, its ratio) | | 2 / 4 | ≤ +0.003 (CI ∋ 0) | |

**0 vs 3: nothing** (every 0v3 CI contains 0), as expected from §1 (no third-order structure in 0/3).

## 3. 8-class check (decides): MLP 1×64, `train_v2` recipe, 3 copies, `dev_report` at 27.77 µs

Base V7e on these 3 copies, seeds 0–4: Q 0.5392, 0.5491, 0.5371, 0.5495, 0.5431 (mean 0.5436),
AUC 6v7 0.800, 0v3 0.946, a_k 0.76 0.99 0.91 0.84 0.96 0.96 0.66 0.69. Ratio = Q(arm) / Q(base) at
the same seed; CI = t-interval over seeds (training-seed noise only; dev is shared). Arms run on
seeds 0–2 only are flattered by ≈ +0.5 %: base seeds 0 and 2 are the two lowest (for 5-seed arms
the seed-0–2 mean is 0.4–1.2 % above the 5-seed mean).

| arm (added to V7e) | cols | Q mean | ratio (per seed) | CI95 | AUC 6v7 | a_6, a_7 |
|---|---|---|---|---|---|---|
| — (V7e, 3 copies) | 0 | 0.5436 | — | | 0.800 | 0.66, 0.69 |
| **`m3_all`** | 14 | **0.5658** | **×1.041** (1.050, 1.038, 1.055, 1.029, 1.032) | [1.027, 1.055] | **0.834** | 0.70, 0.71 |
| `m3_all` + `skewlf` | 17 | 0.5654 | ×1.044 (1.045, 1.027, 1.059; seeds 0–2) | | 0.836 | 0.71, 0.69 |
| `m3_big` (`m3_all` + 7 pairs to lag 24) | 21 | 0.5639 | ×1.038 (1.060, 1.016, 1.049, 1.023, 1.040) | [1.015, 1.060] | 0.836 | 0.71, 0.70 |
| `m3_xl` (10 long pairs) | 10 | 0.5594 | ×1.029 (1.041, 1.018, 1.041, 1.013, 1.033) | [1.013, 1.045] | 0.826 | 0.69, 0.70 |
| `m3_long` + `mac5` | 11 | 0.5591 | ×1.029 (1.038, 1.025, 1.058, 1.003, 1.019) | [1.003, 1.054] | 0.827 | 0.69, 0.70 |
| `m3_long` + `skewlf` | 9 | 0.5589 | ×1.028 (1.034, 1.031, 1.031, 1.005, 1.040) | [1.012, 1.045] | 0.828 | 0.69, 0.70 |
| `c3_wide` | 9 | 0.5541 | ×1.023 (1.018, 1.022, 1.028; seeds 0–2) | | 0.824 | 0.69, 0.69 |
| `m3_sel8` (8 pairs picked on the clean fit copy) | 8 | 0.5555 | ×1.022 (1.018, 1.013, 1.033, 1.020, 1.025) | [1.013, 1.031] | 0.820 | 0.68, 0.70 |
| `m3_long` | 6 | 0.5551 | ×1.021 (1.040, 1.025, 1.025, 0.997, 1.020) | [1.002, 1.041] | 0.822 | 0.68, 0.70 |
| `lev3` | 3 | 0.5538 | ×1.019 (1.026, 1.011, 1.034, 1.011, 1.012) | [1.006, 1.032] | 0.815 | 0.69, 0.68 |
| `mac5` | 5 | 0.5532 | ×1.018 (1.025, 1.018, 1.040, 1.004, 1.002) | [0.998, 1.037] | 0.821 | 0.69, 0.69 |
| `skewlf` | 3 | 0.5522 | ×1.016 (1.030, 1.012, 1.020, 1.009, 1.009) | [1.005, 1.027] | 0.818 | 0.69, 0.68 |
| `c3_816` (c3 at ±8, ±16) | 4 | 0.5492 | ×1.010 (0.999, 1.008, 1.021, 1.014, 1.009) | [1.000, 1.020] | 0.815 | 0.70, 0.67 |

≤ ×1.018 on seeds 0–2 (so ≈ ×1.01 at 5 seeds): `m3_a` 1.018, `skew` 1.017, `m3_l3` 1.015, `m3_l4`
1.013, `m3_2` 1.012, `m3_3` 1.008, `m3_short` 1.008, `skewlf1` / `skewlf2` 1.008 / 1.007, `rc3b`
1.006, `rc3` 1.004, `dc3b` 1.004; `skewlf_phys` (physical-time widths) 1.011 at 5 seeds. AUC 0v3 is
0.945–0.948 in every arm (base 0.946). Full table with a_k: diagnostics JSON, `mlp8.rows`.

Reading:
- The signal is real and it is the **off-diagonal bispectrum**: the full 14-entry m3 grid gains
  ×1.041 (all 5 seeds ≥ ×1.029; AUC 6v7 0.800 → 0.834, above the convolutional teacher's 0.82),
  while its halves gain much less (`m3_short` ×1.008, `m3_long` ×1.021, `m3_a` ×1.018): the MLP
  needs the short- and the long-lag pattern together. It saturates at ≈ 14 entries (21 entries:
  ×1.038). The other families (smoothed skewness, c3 of the smoothed source, leverage, longer
  diagonal c3) are noisier projections of the same object and add nothing on top of it
  (`m3_all` + `skewlf` ×1.044 vs ×1.041).
- Diagonal c3 at long lags is the weakest way to reach it (`c3_816` ×1.010): a single s² · s
  product is dominated by the few largest samples, whereas m3 at three distinct times averages
  better.
- Per column, the 3-column families are the most efficient (`lev3` ×1.019, `skewlf` ×1.016), but
  each needs a new loop; m3 entries fit in V7e's existing fused `c3` loop.

## 4. Price and net effect

Score ∝ Q · t̄^−½, so a family pays for itself if latency ratio ≤ (Q ratio)². Per-column price:
optimistic ≈ 0.05 µs local ≈ 0.18 % of Score (one multiply-accumulate pass, task brief);
pessimistic ≈ 0.33 % per column (V6 → V7: 12 columns of 2 new ops cost ≈ +0.8 µs cold local,
`experiments/diagnostics/20261111-v7-c3-price.json`, and ×1.081 in Colab, STATUS).

| arm | cols | Q ratio [CI] | net Score, optimistic | net Score, pessimistic | break-even latency ratio |
|---|---|---|---|---|---|
| `m3_all` | 14 | 1.041 [1.027, 1.055] | +1.5 % | −0.7 % | ×1.083 (×1.055 at the CI's low end) |
| `m3_sel8` | 8 | 1.022 [1.013, 1.031] | +0.7 % | −0.5 % | ×1.044 |
| `lev3` | 3 | 1.019 [1.006, 1.032] | +1.3 % | +0.9 %, minus a new op's fixed cost | ×1.038 |
| `skewlf` | 3 | 1.016 [1.005, 1.027] | +1.1 % | +0.6 %, minus a new op's fixed cost | ×1.032 |

Two more discounts: ≈ 30 arms were compared on the same dev, so the best ratios carry a
winner's-curse bias of the order of the seed SE (≈ 0.5 %); and these models use 3 training copies,
not V7e's 10.

## 5. Recommendation

**Nothing worth its latency for the 12-nov delivery.** V7e does miss a 6v7 signal (the
off-diagonal third-order structure of s out to lags ≈ 16: Q ×1.041 [1.027, 1.055] on dev with 14
columns, AUC 6v7 0.800 → 0.834). But the expected net Score is −0.7 % … +1.5 % (3-column families:
≈ +0.5 … +1 % before a new op's fixed cost). That is below what val_shifted (paired Q CI ≈ ±2–3 %)
and one Colab A/B session can resolve, and it needs a kernel change on delivery day.

If the team revisits it after the delivery, the only candidate with a plausible net > +1 % is
**`m3` = the 14-entry grid fused into V7e's existing `c3` loop**: the zero-padded row `zr` already
holds s followed by zeros; each entry is one more accumulator `q += u * zr[t+P+j] * zr[t+P+k]`
(u = zr[t+P]) with divisor L − k; the padding needs ≥ 16 zeros (`aux_free` = 248). Adopt only if
the Colab A/B latency ratio vs V7e is ≤ ×1.05 and paired val_shifted Q confirms ≥ ×1.03.

Proposed op (kernel contract; s = s01 exactly as V7e's `c3`):
`{"op": "m3", "ch": ["s01"], "pairs": [[1,2],[1,3],[2,3],[1,4],[2,4],[3,4],[2,6],[3,6],[4,6],[4,8],[2,8],[6,8],[8,16],[4,12]]}`

```python
import numpy as np

TINY = 1e-12
M3_ALL = (
    (1, 2),
    (1, 3),
    (2, 3),
    (1, 4),
    (2, 4),
    (3, 4),
    (2, 6),
    (3, 6),
    (4, 6),
    (4, 8),
    (2, 8),
    (6, 8),
    (8, 16),
    (4, 12),
)


def source(z0, z1):
    """s01 = (z0 + z1) standardised (population sd); z = fill_fast-cleaned, mean/pop-sd z-scored."""
    s = np.asarray(z0, np.float64) + np.asarray(z1, np.float64)
    s = s - s.mean()
    sd = np.sqrt((s * s).mean())
    return s / sd if sd > TINY else np.zeros_like(s)


def m3(z0, z1, pairs=M3_ALL):
    """m3(j, k) = sum_{t=0}^{L-1-k} s_t s_{t+j} s_{t+k} / (L - k), 0 < j < k."""
    s = source(z0, z1)
    L = len(s)
    return [float((s[: L - k] * s[j : L - k + j] * s[k:]).sum() / (L - k)) for j, k in pairs]
```

Per-sample references of the runners-up (`skewlf_ref`, `mac5_ref`, and `m3_ref` for any pair
list) are in `scripts/alt_signal_hunt3.py`; `refs` checks them against the batch versions (max
|diff| ≤ 1.3e-15).

Caveats: dev uses our own shift model (shift v1); third-order statistics are spike-sensitive (they
rely on `fill_fast`'s despike, as `c3` and `trev` do); the latency figures are estimates, not
measurements.
