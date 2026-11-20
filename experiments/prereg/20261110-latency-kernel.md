# 20261110-latency-kernel — a cheaper NaN/spike fill and output layer cut the kernel time without changing predictions

- **Date / author:** 2026-11-10, José Carlos Riego.
- **Hypothesis:** the compute part of `predict` (bench 12.8 µs in Colab, 30.6 µs in the harness)
  can be cut with two changes that keep every prediction identical; a third change (float32
  weights) may cut the harness overhead itself by shrinking the memory `predict` touches.
- **Evidence (profile on the M3, 500 `val_shifted` samples, kernel 7.0 µs):**
  - `_fill` (NaN and spike interpolation) takes 2.4 µs, half of the feature time (4.8 µs). It
    is three scalar, branchy passes per channel; 67 % of the channels have a NaN, so a
    "clean channel" shortcut alone gives little (prototype: 2.37 → 2.19 µs).
  - The 40 autocorrelation passes take 1.1 µs (already vectorised): not the bottleneck that
    the latency-wrapper notes assumed.
  - The MLP takes 1.05 µs; a row-wise output layer that skips inactive hidden units takes
    0.78 µs with the same decisions on 500/500 samples.
  - In the Colab harness our model pays ≈ +18 µs over its bench and a probe with the same
    compute only +7 µs. The probe touches 4 KB; our kernel touches ≈ 60 KB (39 KB of float64
    `W1`), more than the 32 KB L1 of the Colab CPU, whose only physical core is shared with the
    harness process.
- **Minimal change:**
  - **B (candidate, identical arithmetic per element):** `fill_fast` in `features/v1.py`:
    the two statistics passes written branch-free (vectorisable), one vectorised copy that
    counts the outliers, and an interpolation pass that only walks the bad runs; no NaN
    fraction (v1 does not use it). Output layer row-wise, skipping inactive units.
    `make_predictor(..., fast=False)` keeps the current kernel as the reference.
  - **C (variant):** B with `W1`/`W2` stored as float32 (arithmetic still in float64). Not
    bit-identical: quality is re-evaluated.
  - `baselines/v1_ref` becomes the kernel delivered today; `baselines/v1_f32` is C. The old
    wrapper variants (`v1_lean`, `v1_alloc`, old `v1_ref`) are removed: their question is
    answered.
- **Expected Δlatency:** M3 kernel 7.0 → ≈ 5.3 µs (B). Colab harness 30.6 → 26-28 µs for B
  (+5 % to +9 % of Score); C unknown, −0 to −5 µs more if the cache explanation holds.
- **Expected Δscore_hat:** ΔQ = 0 for B. For C, |ΔQ| < 0.2 %.
- **Success criterion:**
  1. B: predictions identical to the reference on the 40 012 rows of `val` + `val_shifted`,
     features equal within 1e-9, and the robustness battery unchanged.
  2. C: paired Δscore_hat at equal latency on `val_shifted` with |Δ| < 0.5 % of score_hat (it
     is a rounding change, not a model change); number of changed predictions reported.
  3. Colab, same session, harness on `val`, 3 rounds with rotating order: the candidate is
     faster than the reference on average and in ≥ 2 of 3 rounds. This criterion decides.
  The local bench is reported but does not decide (CLAUDE.md §6).
- **Decision rule, fixed now:** deliver C if it passes 2 and beats B in Colab on average and in
  ≥ 2 of 3 rounds; otherwise deliver B if it passes 1 and 3; otherwise REJECT and keep the
  current kernel.
- **Limits:** Colab varies ±15-20 % between sessions (only same-session numbers count);
  3 rounds is a small sample; `test_demo` is not used.
- **Deviations from /experiment:** no `sota-researcher`.
- **Time budget:** ≈ 1.5 h plus one Colab run by the user.

## Result (2026-11-10)
- Run: `experiments/runs/20261110-latency-kernel.json`; Colab A/B in
  `experiments/colab/colab_eval_e954bdb.json`.
- **Decision: ADOPT, delivering C** (fast kernel + float32 weights). Harness latency in Colab
  30.6 → 27.8 µs with identical predictions: ≈ +5 % of Score by the √ law.

| Harness on `val` in Colab, mean latency (µs) | round 1 | round 2 | round 3 | mean | Score vs reference (√ law) |
|---|---|---|---|---|---|
| reference: kernel delivered before (`baselines/v1_ref`) | 30.40 | 31.43 | 30.07 | 30.63 | |
| B: fast fill + row-wise output layer, float64 weights | 28.44 | 29.67 | 29.06 | 29.06 | ×1.027 |
| **C: B with float32 weights (`model.py`)** | 27.53 | 26.98 | 28.81 | **27.77** | **×1.050** |

  Orders per round: [ref, B, C], [B, C, ref], [C, ref, B]. 20 006 samples per run, same
  accuracy in the 9 runs. The Score ratios come from the √ law, not from a measured Score (the
  file ends before the budget).
- **Criteria:**
  1. B identical predictions: PASS (0 differences on the 40 012 rows of `val` + `val_shifted`;
     robustness battery unchanged).
  2. C quality: PASS. 0 changed predictions on `val`, `val_shifted` and `test_demo` (labels
     not used), so Δscore_hat = 0 at equal latency. With this artifact W1/W2 are exact in
     float32 (the logits do not move at all).
  3. Colab: PASS. Both B and C beat the reference in 3 of 3 rounds; C beats B in 3 of 3.
  Decision rule applied as pre-registered: C.
- **score_hat** of the delivered model with the Colab-measured latency (27.8 µs): **181.5**
  [154.9, 210.4] on `val_shifted` v1 (the CI does not include the latency uncertainty). The run
  JSON stores 174.9, computed with the latency estimated from the local bench (29.9 µs); the
  leaderboard now shows the measured one, marked with *.
- **Below the expectation:** B was expected at 26-28 µs and gave 29.1; the kernel time in the
  Colab bench fell 12.8 → 11.5 µs, but ≈ 16-17 µs of harness overhead remain.

### What was learnt
- On the M3 bench B and C are equal (5.71 vs 5.68 µs) but C is faster in the Colab harness, as
  expected if part of the overhead is cache refill after the harness process runs on the same
  physical core: less memory touched per call, less overhead. Not proven: the C-B difference
  per round (−0.91, −2.70, −0.24 µs) is a 3/3 sign test (p = 0.125), and B's single
  `harness_val` run of the same session (27.35 µs) is below C's mean. **C ≥ B is not
  resolved; C beats the reference clearly.**
- Overhead in the Colab harness is now ≈ 16 µs over a ≈ 11.5 µs kernel: the next gains need
  less memory per call (smaller hidden layer, fewer features) or fewer passes, both of which
  change the model and need retraining.

### Deviations from the pre-registration
- `baselines/v1_f32` (C) was removed after the A/B when C became `model.py`; the A/B is
  reproducible from commit e954bdb. No baseline for B is kept.
- The calibration point (`harness_latency_factor_colab.json`, `factor_model` 2.02 for the M3)
  was measured on B, not on the delivered C: the local estimate is +7.7 % above the measured
  latency.

### Review (critic): APPROVE, recommendation deliver C
- Verified: 2 numba signatures after setup and after harness-like inputs; worst first call
  0.024 ms (numba 0.64) and 0.074 ms (numba 0.61.2 / numpy 2.1.3); 0 of 4 000 predictions
  differ between the two environments.
- Addressed: the `fill_fast` docstring no longer claims bit-identical values (it squares in
  float64 where `_fill` squares float32 inputs in float32; one point can differ with
  |mean|/sd ≫ 1e3 plus a spike, never seen in real data, where |mean|/sd ≤ 14); a contract test
  fails if a retrained W1/W2 is not exact in float32; `model.py` sizes the work array with the
  real number of classes.
- Recorded: the Windows reference run (`20261111-v1-ref-windows`) and its `factor_model` were
  measured on the previous kernel; after this merge Alberto has to re-run `make model-factor`
  and register a new reference before comparing.
