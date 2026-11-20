# Model card: v2-v7e-mlp64 ("V7e"; delivered until 12-nov, replaced by its distilled version B5)

- **What it is:** 60 summary features of the 4-channel series computed by one generated numba kernel
  (`tsclf.features.v2`, specification and hash in `config.json`), and an MLP 1×64 (ReLU) whose weights are
  stored as flat float32-exact arrays (`weights.npz`). Standardisation is folded into layer 1; the prior
  correction (logit adjustment) and per-class decision biases are folded into layer 2.
- **Features:** per-channel relative scale (4 channels), autocorrelation of ch0/ch1 at 10 lags, increment
  roughness and time asymmetry (lag 3) of ch0/ch1, 6 cross-channel correlations, sample rate, **plus statistics of
  the common source of ch0 and ch1**, `s01` = standardised (z0 + z1): autocorrelation of s² at lags 1, 2, 4, 8, 16
  (volatility clustering); `volwin` (dispersion of the energy in windows of 8/16/32 samples); `env` (phase-plane
  envelope ratio and dispersion) and `envacf` (autocorrelation of that envelope at lags 2-64); time asymmetry at lags
  1, 2; and `c3` (third-order cumulants mean(s_t² s_{t+k}), k = ±1, ±2, ±4). It is V7r minus 20 inherited columns that
  the source statistics made redundant (per-channel moments/zcr/increment moments/acfsq-8, 4 MiniRocket columns,
  acfsq(s01) 32/64): same quality, shorter kernel (experiment `20261111-v7r-economy`).
  Rationale (`docs/research/20261111-signal-hunt.md` and `docs/research/20261111-signal-hunt-2.md`): ch0 and ch1 observe the same source with independent
  noise; the hard pairs differ in the envelope of that source (0 vs 3, 6 vs 7) and in its third-order structure.
- **Kernel options:** `config.json["kernel_options"]` = `fast_fill` (one compact NaN/spike cleaning loop),
  `fuse_lags` (all acf/acfsq lags of a channel in one loop), `chan_loops` (one copy of the per-channel code in a
  runtime channel loop) and `fuse_more` (all trev/c3/envacf lags of a channel in one loop). They change latency
  only: no decision differs from the plain kernel (val_shifted 0 / 20 006, max |Δlogit| 3e-14). chan_loops +
  fuse_more: ×0.952 harness latency vs fast_fill + fuse_lags (A/B a879b4b, Intel Xeon only).
- **Training data:** fit rows of our train split (train minus the calibration hold-out), ten copies: clean
  (label-dependent channel swaps of the train file undone) and nine with our shift model v1 (heavy-tailed
  noise, spikes, NaN gaps, `level` resampled) at noise ×0.4, 0.5, 0.6, 0.7, 0.8, 1.2, 1.3, 1.4, 1.6. MLP seed 0.
- **Decision biases:** coordinate ascent of the expected official Score on the calibration hold-out
  perturbed with the shift model v1 (dev, seeds 101-105).
- **Quality (val_shifted, 20 006 rows, our shift model):** Q ratio vs V7r ×1.010 (CI95 [0.990, 1.030]); V7r vs V7
  ×1.023, V7 vs V6 ×1.149, V6 vs M4 ×1.296. Recall per class 0.780 0.985 0.914 0.859 0.949 0.965 0.661 0.694; pair AUC
  0v3 0.952, 6v7 0.824. test_demo (sanity only): accuracy 0.83 (same as V7r).
- **Latency (Colab harness, same-session A/B ratios, Intel Xeon):** E3 / V7r = 0.933 (A/B baad353, 5 / 5 rounds faster);
  V7r (delivered options) / V6 compact ≈ 1.03 (A/B 6fbdede, e9fff91). Expected Score ≈ ×1.045 vs V7r, ≈ ×1.2 vs V6.
  Absolute values vary by CPU and session (≈ 27-35 µs on Intel, ≈ 19-21 µs on AMD for V6/V7 kernels).
  Setup ≈ 4-5 s locally, ≈ 15-30 s in Colab (cap 120 s).
- **Inference dependencies:** numpy, numba (stdlib otherwise).
- **Retrain (only on purpose: it overwrites the delivered artifact):**
  `uv run python scripts/train_v2.py --config configs/model_v2_v7e.yaml --export artifacts/v2_v7e` (the
  config's `kernel_options` are written to `config.json`; a test requires them in the delivered artifact).
