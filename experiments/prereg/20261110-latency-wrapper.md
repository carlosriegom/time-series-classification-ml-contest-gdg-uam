# 20261110-latency-wrapper — a leaner predict path cuts the harness latency in Colab without changing any prediction

- **Date / author:** 2026-11-10, José Carlos Riego.
- **Hypothesis:** most of the gap between our bench and our harness latency in Colab is paid by
  our own `predict` path when it runs cold, not by the harness. Slimming that path lowers the
  harness latency in Colab while every prediction stays identical.
- **Mechanism / evidence** (`experiments/colab/colab_eval_893a388.json`, one Colab session):
  - a probe whose `predict` is one numba call with one array pays +6-7 µs in the harness over
    its bench (2.8 → 8.4, 8.7 → 15.8, 34.6 → 41.6 µs);
  - model v1 pays +21 µs (bench 25.6 → harness 47.0 µs; +37 µs in another session).
  - What our path has and the probe has not: `meta_scalars` (dict lookups, two `np.isfinite`
    on Python floats, `level` and `group` parsed and discarded; 0.73 µs warm on the M3), a
    numba dispatch with 9 arguments, 7 of them arrays (type check and unboxing per argument),
    two `np.empty` per call in the feature kernel, and 39 KB of float64 weights.
  - Colab gives 2 vCPUs on one physical core; between two `predict` calls the harness runs in
    the sibling thread, so interpreter, numpy and dispatcher code are likely cold each time.
- **Minimal change (no feature, weight or decision changes):**
  - `tsclf.inference.mlp_v1.make_predictor(W1, b1, W2, b2)`: a kernel with the weights frozen
    as constants and one preallocated work array → 3 arguments (series, sample_rate, work);
  - the feature kernel takes its two small scratch arrays from the work array (no allocation);
  - `model.py`: `sample_rate` read directly (`float(meta["sample_rate"])`, 1.5 on any failure;
    non-finite handled in the kernel), no `meta_scalars`; the fallback input for unexpected
    shapes is a preallocated read-only array (no new numba signature in the scored phase);
    writable inputs are warmed up too.
  - `baselines/v1_ref/model.py`: the current `predict` path kept as the A/B reference.
  - `notebooks/colab_eval.ipynb`: a cell that runs the harness on both models, alternating
    (A, B, A, B), on `val`.
- **Expected Δscore_hat:** Δln Score = −½ Δln t̄, ΔQ = 0 exactly. Harness latency in Colab
  −5 to −15 µs (47 → 32-42 µs): +6 % to +21 % of Score. Local bench −0.5 to −1.0 µs.
- **Success criterion (all three):**
  1. predictions identical to the reference on every row of `val` and `val_shifted`
     (40 012 rows) and on the robustness battery;
  2. local bench: mean lower than the reference in interleaved runs (A, B, A, B, 5 repeats
     each), every B repeat below every A repeat;
  3. Colab, same session, harness on `val`, alternating: both B runs faster than both A runs
     (mean latency). This is the criterion that decides; §6 requires latency gains to be
     confirmed in Colab.
  The paired bootstrap of §6 adds nothing here: Q is identical, so Δscore_hat is the latency
  ratio alone.
- **Decision rule:** ADOPT if 1-3 pass. If 1 fails: fix or REJECT. If 3 fails with 1-2
  passing: REJECT the hypothesis (the cost is elsewhere) but the wrapper may stay if it is not
  slower.
- **Limits:** Colab latency varies ±15-20 % between sessions and is bimodal within one; only
  same-session comparisons count. Two runs per model is a small sample. `test_demo` is not
  used.
- **Deviations from /experiment:** no `sota-researcher`.
- **Time budget:** ≈ 1.5 h plus one Colab run by the user.

## Result (2026-11-10)
- Run: `experiments/runs/20261110-latency-wrapper.json`; Colab files
  `experiments/colab/colab_eval_d30cc02.json` (first A/B) and `colab_eval_c79ef56.json`
  (confirmatory A/B).
- **Decision: ADOPT**, delivering the frozen-weights kernel with 3 arguments
  (`make_predictor`). Harness latency in Colab 50.1 → 30.6 µs with identical predictions:
  ≈ ×1.28 of Score by the √ law.

| Harness on `val` in Colab, mean latency (µs) | round 1 | round 2 | round 3 | mean | Score vs reference (√ law) |
|---|---|---|---|---|---|
| reference: old wrapper (`baselines/v1_ref`) | 48.57 | 50.48 | 51.34 | 50.13 | |
| lean wrapper, 9-argument kernel (`baselines/v1_lean`) | 35.54 | 34.39 | 35.56 | 35.16 | ×1.19 |
| **lean wrapper, frozen weights, 3 arguments (`model.py`)** | 30.67 | 30.22 | 30.80 | 30.56 | **×1.28** |
| exploratory: frozen weights, scratch allocated inside, 2 arguments (`baselines/v1_alloc`) | 29.80 | 30.85 | 31.09 | 30.58 | ×1.28 |

  Confirmatory run: 3 rounds, the order rotates every round, 20 006 samples per run, same
  accuracy (0.8313) in the 12 runs. The harness `score` is the same in all of them because the
  file ends before the time budget: the Score ratios above come from the √ law, not from a
  measured Score.
- **Criteria:**
  1. Identical predictions: PASS. 0 differences on the 40 012 rows of `val` + `val_shifted`,
     for the three new paths. In a battery of 264 odd inputs only `meta=None` differs (the old
     wrapper returned the fallback class, the new ones predict with the neutral sample rate);
     the official `Sample` only accepts a dict.
  2. Local bench (M3, interleaved, median of 15 repeats): reference 7.47 µs, lean 6.49 µs
     (PASS, all its repeats below all the reference ones), **frozen 7.61 µs (FAIL: slower than
     the reference locally)**.
  3. Colab, same session: PASS for both. Every run of the frozen kernel is faster than every
     run of the lean one, and every run of both is faster than every run of the reference, in
     the first A/B (2 rounds) and in the confirmatory one (3 rounds).
- **score_hat of the delivered model** with the latency measured in Colab (30.6 µs):
  ≈ 173 on `val_shifted` v1 (Q unchanged; 138.9 was computed with an estimated 47.4 µs, and
  the same model with the old wrapper measured 50.1 µs in this session, i.e. ≈ 135).

### What was learnt
- The fixed harness cost in Colab is small: a probe with one numba call pays +6-7 µs over its
  bench. The old wrapper paid +20-37 µs. `meta_scalars` alone was worth ≈ 15 µs in the Colab
  harness (0.7 µs on the M3 bench), and going from 9 to 3 kernel arguments another ≈ 4.6 µs.
- **The M3 bench does not rank predict paths as Colab does**: the frozen kernel is the slowest
  of the three locally and the fastest in the Colab harness. Changes of the predict path are
  decided by a same-session A/B in Colab, not by `make bench`.
- The exploratory 2-argument variant ties with the delivered one (30.58 vs 30.56 µs): going
  below 3 arguments gives nothing more.

### Deviations from the pre-registration
- The decision rule was "ADOPT if 1-3 pass". The delivered variant fails criterion 2. It is
  adopted because the Score is computed in Colab and criterion 3 was declared the one that
  decides; the lean variant, which passes the three, is kept in `baselines/v1_lean`.
- `model.py` was the lean variant when the first A/B ran and was switched to the frozen one
  after seeing it (winner's curse risk, with the frozen kernel always running last). The
  confirmatory A/B with rotating order and 3 rounds was run for that reason, with the rule
  "frozen if it wins on average and in ≥ 2 of 3 rounds" fixed before it: it won the 3.
- The frozen kernel was the original "minimal change"; the lean 9-argument variant and the
  2-argument one were added during the experiment.
- No paired bootstrap (Q is identical).

### Review (critic): REQUEST_CHANGES, addressed
- Contract verified independently: always a native `int`; 2 numba signatures after setup and
  still 2 after 3 000 harness-like samples and odd metas; no stale state through the work
  array; same predictions with numba 0.61.2 / numpy 2.1.3; `make submit-check` READY.
- Addressed: parity test of the delivered kernel against `predict_v1` (random weights, two
  hidden sizes, poisoned work array) and a contract test that no harness-like input adds a
  numba signature; confirmatory A/B with rotating order; this Result with the deviations.
- Calibration (finding): the local → Colab estimate was ×1.8 off for the new path. It now
  uses the Colab/local bench ratio of the model itself (`factor_model` 1.69) and a
  harness/bench point of this path (2.39); runs of the old wrapper carry their measured Colab
  latency (`latency_colab_us_measured`). The estimate only holds while the predict path does
  not change.
- Not fixed: an F-ordered or non-contiguous input of the right shape would compile a new
  signature (≈ 0.66 s). The harness always sends C-contiguous arrays; a check would cost
  ≈ 50 ns per call.
