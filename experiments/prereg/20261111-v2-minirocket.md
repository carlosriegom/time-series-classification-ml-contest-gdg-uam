# 20261111-v2-minirocket — a few MiniRocket columns on ch0/ch1 separate 0 from 3 at a price the Score pays

- **Date / author:** 2026-11-11, José Carlos Riego. PLAN_V2 OT-2, track A.
- **Hypothesis:** the MiniRocket bound (20261110-minirocket-bound) found 0/3 information beyond v1
  (+0.056 AUC vs the delivered MLP). A handful of MiniRocket columns concentrated in 1-2 (channel,
  dilation) groups captures part of it; added to v2-E1 (49 features) they raise Q by more than their
  latency costs (≈ 0.5 µs local per group + ≈ 0.07 µs per extra column; ×2 in Colab).
- **Mechanism / break-even:** +5 pp on a_0 and a_3 → ×1.067 Score; one group of 8 columns ≈ 1 µs local
  ≈ 2 µs Colab ≈ −3.5 % Score. A gain ≥ ~+2 pp on a_0/a_3 is needed for one group.
- **Candidate pool, fixed now:** MiniRocket columns on the v2 z-normalisation of **ch0 and ch1** only
  (EDA §3: the class lives there; ch2/ch3 spectra are class-invariant): 84 kernels × 10 dilations
  (1, 2, 3, 4, 6, 8, 11, 16, 23, 31) × 2 biases, padding by the MiniRocket rule ((kernel + dilation
  index) even), biases = quantiles of the convolution on fit rows (`tsclf.models.minirocket.fit_biases`
  applied to `tsclf.features.v2.zscore_batch` output, i.e. the z the kernel reads). 3 360 columns.
- **Selection (fit rows only; dev and val_shifted are not read):** 24 000 random fit rows × 3 copies
  (clean, shift ×0.6 seed 401, shift ×1.4 seed 402), class 0 and 3 rows only; split 70/30 by
  original row into A (select) and B (check).
  1. Logistic regression 0 vs 3 on standardised E1 features, fitted on A.
  2. Greedy forward by score test: the candidate with the largest |corr(column, residual)| on A;
     refit; repeat. **Group 1** = (channel, dilation) of the first pick; then only columns of group 1
     until k = 8. **Group 2**: the best column outside group 1, then its group until 4 more.
  3. Report on B: AUC 0v3 of the logistic on [E1 + first k] for k = 0, 1, 2, 4, 8 (group 1) and + group 2.
- **Variants trained with `scripts/train_v2.py` on dev (3 seeds, priced), v1 recipe, H 64:**
  M4 = E1 + group 1 first 4 columns; M8 = E1 + group 1 (8 columns); M12 = M8 + group 2 (4 columns).
- **Selection rule (dev, fixed now):** winner = highest mean dev score_hat; a candidate only if it beats
  E1 on the same dev run (194.07 ± 2.40 over seeds 0-2) by ≥ 2.8 (2 × sd/√3).
- **Confirmation (only for a candidate):** export seed 0, register on val_shifted, paired bootstrap vs
  `20261111-v2-economy` (CI95 of Δscore_hat > 0 with the estimated latencies; Q-alone Δ reported),
  Colab A/B vs the delivered E1 (≥ 3 rounds, rotating order), `test_demo` once (veto: Q-alone Δ on
  test_demo below −10 % at equal latency → not adopted).
- **Expected:** group-1 AUC 0v3 on B +0.01 to +0.03; dev score_hat ±3 % (probably near break-even).
- **Limits:** the score-test greedy is a linear proxy for a non-linear MLP; dev is the selection set
  (optimistic, as in 20261111-v2-economy); 6/7 is not targeted (the bound found ~nothing beyond the
  delivered MLP); latency confirmed only by the Colab A/B.
- **Time budget:** ≈ 2 h.

## Result (2026-11-11)
- Selection (`scripts/select_minirocket.py`, fit rows, `experiments/dev/minirocket_selection.json`):
  logistic AUC 0v3 on the check rows B 0.773 (E1) → 0.840 (4 columns, ch0 d=1) → 0.856 (8) →
  0.879 (+ 5 columns of ch1 d=2). Specs `configs/features_v2_m{4,8,12}.json`.
- Dev (3 seeds, priced; `experiments/dev/model_v2_m*.json`):

| variant | features | est. Colab µs | Q | dev score_hat | Δ vs E1 (194.07) |
|---|---|---|---|---|---|
| E1 | 49 | 25.77 | 0.360 | 194.07 ± 2.40 | |
| M4 | 53 | 27.12 | 0.374 | 196.77 ± 3.59 | +2.70 |
| M8 | 57 | 27.53 | 0.373 | 194.75 ± 3.11 | +0.68 |
| M12 | 62 | 28.60 | 0.379 | 194.14 ± 1.72 | +0.07 |

- **Decision: REJECT under the pre-registered rule** (no variant beats E1 by ≥ 2.8; M4 misses by 0.1).
  The columns do add quality (Q +4 to +5.4 %, AUC 0v3 0.842 → 0.876-0.889 on dev) but the
  (channel, dilation) group cost ate it: +0.64 µs local for 4 columns.
- **Found while checking that price:** the group costs 0.28 µs in a standalone loop but 0.59 µs in
  the generated kernel, because the generated code read the series length at run time
  (`L = series.shape[1]`). With L as a compile-time constant the group costs half and the whole kernel
  speeds up (E1 4.47 → 4.34 µs local, identical predictions). Followed up as a new experiment,
  `20261111-v2-minirocket-b`, not as a re-reading of this one.
