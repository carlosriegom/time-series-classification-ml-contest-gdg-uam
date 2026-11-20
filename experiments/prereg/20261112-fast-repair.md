# 20261112-fast-repair — bit-identical cleaning that skips clean blocks (latency only)

- **Date / author:** 2026-11-12 02:08 (committed before the kernel option exists and before any bench of it),
  José Carlos Riego. Branch `exp/20261112-fast-repair`.
- **Base:** B5 (delivered, `artifacts/current`, tag `b5-deliverable`): V7e's kernel (kernel_options fast_fill +
  fuse_lags + chan_loops + fuse_more) with distilled weights. Official `colab.ipynb` 12-nov: 17.65 µs.
- **What was already measured (exploratory, scratchpad, before this file):** op-by-op warm profile of B5's
  features on the Mac: cleaning (`fill_znorm_channel` × 4 channels) 2.2 µs of 3.6 µs of features; inside it the
  spike/NaN repair costs 0.69 µs although only 5.4 of 256 points per repaired channel are bad (70.8 % of the
  channels of val_shifted need repair), because `_repair_channel` walks all 256 points with a branch per point.
  A prototype that marks the bad points as NaN in `buf` during the copy pass (their values are never read: the
  repair overwrites every one of them) and skips blocks of 8 whose sum is not NaN was bit-identical to the
  current function on 17 228 channels (val_shifted + adversarial inputs) and took 1.84 vs 2.21 µs per sample.
- **Hypothesis:** the same change in the delivered kernel lowers the harness latency (≈ −0.37 µs local warm,
  ≈ −0.75 µs in Colab at a ×2 compute factor: −3 to −4 %, Score +1.5 to +2 %) with **identical decisions**.
- **Change:** kernel option `fast_repair` (default False: every existing artifact keeps its kernel; requires
  `fast_fill`), which calls `fill_znorm_channel_fr` instead of `fill_znorm_channel`. Tests: bit-identity of the
  channel function and of the whole feature vector against the current path (adversarial inputs), robustness
  (all-NaN, ±inf, constant, 1e6, float32 max), no compilation after setup for the candidate wrapper.
- **Quality:** none to measure: decisions must be identical. Check: 0 differing predictions on val_shifted, val
  and test_demo (identity check only, not a quality look) and bit-identical dev features. Any difference stops
  the experiment.
- **Gate 1 (local, stored before gate 2):** `scripts/cold_bench.py --pollute code`, 9 repeats, `model.py` (B5) vs
  the candidate wrapper `baselines/b5_fr/model.py`; per-repeat ratios. Pass if **median warm ratio ≤ 0.97 AND
  median cold ratio ≤ 0.99**. Otherwise close negative.
- **Gate 2 (Colab A/B, person):** `notebooks/colab_eval.ipynb`, same session, B5 vs candidate, 5 rounds with the
  order rotated. **ADOPT if the mean per-round latency ratio candidate / B5 < 1 AND at least 4 of 5 rounds are
  faster.** No quality term: Q is identical by construction.
- **If adopted:** `"fast_repair": true` in `artifacts/current/config.json` kernel_options (same weights), tests,
  `make submit-check`, official `colab.ipynb`, tag. Hard stop: no adoption after 12:00 on 12-nov.
- **Risks:** the Colab CPU may not reproduce the M3's gain (the repair is branchy code: it can only get
  cheaper, but the gain may be smaller in cold conditions); a session of ±15-20 % noise needs 5 rounds.

## Result (filled after each gate)
- **Identity (before gate 1):** with B5's weights, `fast_repair` gives 0 differing predictions and bit-identical
  logits on val_shifted (20 006), val (20 006) and test_demo (400), and bit-identical dev features (39 995 × 60);
  `tests/test_fast_repair.py` (channel function, feature vector and decisions on > 600 adversarial inputs); the
  contract tests pass on `baselines/b5_fr/model.py`; every existing kernel source is unchanged (36 / 36).
- **Gate 1 (2026-11-12 02:12, Mac M3, load ≈ 2.8; `experiments/diagnostics/20261112-fast-repair-gate1.json`):**
  warm 4.63 → 4.26 µs, per-repeat ratios 0.932, 0.891, 0.919, 0.916, 0.935, 0.928, 0.925, 0.924, 0.919 →
  **median 0.924** (≤ 0.97); cold 8.14 → 7.75 µs, ratios 0.978, 0.938, 0.949, 0.930, 0.839, 0.945, 0.955, 0.958,
  0.957 → **median 0.949** (≤ 0.99); faster in 9 / 9 repeats both ways. **PASS** → gate 2 (Colab A/B).
- **Gate 2 (Colab A/B, 2026-11-12 ≈ 02:15 CET, sha 68d2413, Intel Xeon @ 2.20 GHz family 6 model 79 = Broadwell,
  AVX2, no AVX-512; `experiments/colab/colab_eval_68d2413.json`):** harness on val, 5 rounds, rotated order.
  Candidate / B5 per round: 0.929, 0.976, 0.936, 0.914, 0.916 → **mean 0.934** (< 1), **5 / 5 faster** (whichever
  ran first); means 25.63 → 23.93 µs (**−1.70 µs, −6.6 %**, about twice the expected −0.75 µs: the branchy
  point-by-point repair cost more on this CPU than on the M3). accuracy_all and score identical in all 10 runs
  (0.8817, 30.468). **Decision: ADOPT** (`"fast_repair": true` in `artifacts/current`, same weights). Expected
  Score ×1.035 on this CPU (0.934^−½).
- **Delivery (after gate 2):** PR #58 merged (aa9e056); `make submit-check` READY on aa9e056; the delivered kernel is
  the A/B'd one and the other 18 artifacts' kernels are unchanged; tag **`b5fr-deliverable`** on aa9e056
  (`b5-deliverable` = the same weights without the option, fallback).
- **Confirmation on AMD (not a gate; `experiments/colab/colab_ab_amd_aa9e056.json`, AMD EPYC 7B12, aa9e056,
  harness on 30 000 train samples, 5 rounds alternating):** B5 without the option
  (`baselines/alt_distill_b5/model.py`, same weights and wrapper) vs `model.py`: per round 0.913, 0.866, 0.886, 0.915,
  0.889 → **mean 0.894, 5 / 5 faster** (17.58 → 15.70 µs, −10.7 %), accuracy identical. Official `colab.ipynb` in
  the same session on aa9e056: 3 runs, no failures, accuracy 0.8888 and score 70.42 identical to B5's official run,
  **15.98 µs** (B5's official run, 17.65 µs, was a different session whose CPU was not recorded: probably AMD,
  consistent with the in-session B5 mean of 17.58 µs; the measured gain is the same-session A/B). Score ×1.058 on
  this CPU (×1.035 on the Intel of gate 2) under the main cap scenario; if the official generator doubled the
  per-sample overhead (`speed_of_light.json`, scenario `colab_2x_overhead`, N ≈ 1.95 M), the wall-clock cap
  would bind for both arms and the gain would be ≈ ×1.0 (never a loss). At ≈ 16 µs the AMD runs are close to
  the 30-min wall-clock cap (estimated to bind below ≈ 15.4 µs): a faster kernel would gain ≲ 2 % there.
