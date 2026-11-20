# 20261105-v0-mlp-features — first end-to-end submittable model

- **Date / author:** 2026-11-05, José Carlos Riego
- **Hypothesis:** shift-robust numba features (7-sigma despike, NaN interpolation, scale/offset-
  invariant stats, ACF, cross-correlations) + a 1x64 MLP folded into flat arrays beats the official
  baseline on score_hat by > 5x, mostly through latency (~10 us vs ~6 ms).
- **Mechanism:** EDA of test_demo vs train: isolated spikes in ~15 % of test samples (none in
  train), 2x NaN, +30 % high-frequency noise, wider offsets/gains, uniform classes, and
  label-dependent channel swaps in train (class 6: ch0<->ch2, class 3: ch2<->ch3, ~50 % each)
  that test does not have. Shift model v0 (`src/tsclf/data/shift.py`) reproduces the first four
  and undoes the swaps; it builds val_shifted and one augmented copy of train.
- **Minimal change:** `src/tsclf/features/v0.py`, `src/tsclf/inference/mlp_v0.py`, `model.py`,
  `scripts/train_v0.py`, `scripts/make_val_shifted.py`, `tests/test_v0.py`.
- **Expected Δscore_hat:** baseline 15.85 -> > 80.
- **Expected latency:** 10-20 us bench.
- **Success criterion:** score_hat on val_shifted > 5x baseline; harness without failures.
- **Time budget:** 3 h.

## Result
- val_shifted (NEW hash: not comparable with the baseline row): score_hat 171.6 [163.6, 178.7],
  acc 0.682, min a_k 0.533; bench 10.4 us (harness on this Linux box: 19 us).
- test_demo (sanity only): acc 0.595, a_k 0.50 0.98 0.86 0.60 0.56 0.42 0.22 0.62. Class 6 still
  under the eps floor (mostly predicted as 7): the shift model misses something for 6 vs 7.
- Decision: ADOPT as v0 (first valid submission). Next: separate the confusable pairs (0,3),
  (4,5), (6,7) and explain the class-6 gap.

## Re-evaluation (2026-11-09)
- Re-registered on macos-apple-m3 with numpy 2.4.6 / numba 0.64.0 (Colab versions), the per-machine
  Colab factor (3.86), the harness/bench ratio measured in Colab (1.64) and content hashes of the
  data. Same predictions as before (a_k identical); score_hat 166.4 -> **92.79 [57.32, 141.17]** (≈ 85.5 with the measured 52.3 us).
  The 166 assumed f_Colab = 1.0 (13.8 us); the Colab harness measured 52.3 us for this model.
