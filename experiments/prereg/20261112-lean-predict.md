# 20261112-lean-predict — no Python shape/dtype checks in `predict` (guards moved into numba)

- **Date / author:** 2026-11-12 03:16 (committed before the variant exists), José Carlos Riego. Branch `exp/20261112-lean-predict`.
- **Base:** the delivered model (tag `b5fr-deliverable`, `model.py`). Its `predict` reads `x.series`, compares
  `s.shape` with (4, 256) and `s.dtype` with float32 (a neutral array replaces unexpected inputs so that numba never
  compiles a new signature in the scored phase), parses `sample_rate`, then calls the kernel.
- **Measured before (warm, Mac):** the two checks cost ≈ 74 ns of a 3.7 µs `predict` (≈ 2 %); the harness times
  cold calls, where numpy's dtype comparison code may cost more. Numba 0.64 has `Dispatcher.disable_compile`.
- **Change (candidate `baselines/lean_predict/model.py`, same artifact and weights):**
  - kernel option `shape_guard` (default off; a separate closure, the existing kernels are untouched): the kernel
    returns `ABSTAIN` (−1, a valid answer) if `series.shape != (4, 256)`, before reading it;
  - after the warm-up (read-only and writable inputs, as now) `self._kernel.disable_compile()`: an unexpected
    type (float64, non-contiguous, a list...) raises `TypeError` at dispatch instead of compiling, and `predict`
    returns the fallback class; a non-contiguous (4, 256) float32 array, which today WOULD compile a new
    signature, becomes safe;
  - `predict` = `float(x.meta["sample_rate"])` (neutral 1.5 on failure) + one kernel call, inside `try/except`.
- **Quality:** none to measure: identical decisions on every valid input (check: 0 differing predictions on
  val_shifted, val, test_demo; contract tests on the candidate, including no compilation after setup and valid
  answers for wrong shapes / dtypes / metas). Behaviour changes only for inputs the harness never sends: wrong
  shape → ABSTAIN (was: a prediction on a neutral array), wrong dtype → fallback class (was: neutral prediction).
- **Gate 1 (local, only a regression check: the local bench does not order predict paths like Colab):**
  `cold_bench.py --pollute code`, 9 repeats vs `model.py`: continue unless median cold ratio > 1.01.
- **Gate 2 (Colab A/B, person, `notebooks/colab_eval.ipynb`, 5 rounds rotated):** **ADOPT if mean per-round ratio
  candidate / delivered < 1 AND at least 4 of 5 rounds faster** (Q identical by construction). If adopted:
  `model.py` gets the new `predict`, the delivered artifact declares `shape_guard`, tests, `submit-check`,
  official `colab.ipynb`, tag. Hard stop: no adoption after 12:00 on 12-nov.
- **Expected:** −0.1 to −0.5 µs in Colab (≤ 2-3 % latency, Score ≤ +1.5 %); on AMD close to the wall-clock cap
  (≈ 15.4 µs), so less there.

## Result (filled after each gate)
- **Identity and safety (before gate 1):** 0 differing predictions on val_shifted, val and test_demo; contract
  tests pass on the candidate (28, including no compilation after setup and the no-numba path, where
  `disable_compile` does not exist and is skipped); `tests/test_lean_predict.py` (guarded = unguarded on valid
  inputs, ABSTAIN on wrong shapes, no new signature for non-contiguous / strided arrays). Found on the way: the
  delivered `model.py` compiles a NEW signature for a non-contiguous float32 (4, 256) array (the harness never
  sends one: it builds C-contiguous arrays with `np.frombuffer`); the candidate returns the fallback class.
- **Gate 1 (03:19, Mac, load ≈ 2.9; `experiments/diagnostics/20261112-lean-predict-gate1.json`):** cold 7.81 →
  7.50 µs, per-repeat ratios 0.970, 0.951, 0.935, 0.957, 0.955, 0.958, 0.937, 0.961, 1.092 → **median 0.958**,
  8 / 9 faster; warm median 0.979. Not a regression (threshold 1.01) → **gate 2 (Colab A/B)**.
- **Gate 2 (Colab A/B, 2026-11-12 ≈ 03:22 CET, sha 1942ec7, Intel Xeon @ 2.20 GHz family 6 model 79 = Broadwell;
  `experiments/colab/colab_eval_1942ec7.json`):** candidate / delivered per round 0.893, 0.909, 0.888, 0.912, 0.947
  → **mean 0.910**, **5 / 5 faster** (whichever ran first); means 23.16 → 21.07 µs (**−2.09 µs, −9.0 %**, far
  more than the −0.1 to −0.5 µs expected: cold, numpy's dtype comparison and the tuple of `shape` cost much more
  than their 74 ns warm). accuracy_all and score identical in all 10 runs. **Decision: ADOPT.** Expected Score
  ×1.048 on this CPU (0.910^−½); on AMD, close to the wall-clock cap, less.
- **Adoption:** `model.py` gets the candidate's `predict` and setup (`build_kernel(..., shape_guard=True)`,
  `disable_compile` after the warm-up); the artifact (weights, kernel_options) is unchanged. The new `model.py`
  gives 0 differing predictions and bit-identical logits on val_shifted, val and test_demo vs `20261112-b5fr-mac`;
  `make test` 219 passed (contract tests on `model.py`).
- **Delivery:** PR #60 merged (04a16ae); `make submit-check` READY on 04a16ae; tag **`b5frlean-deliverable`** on
  04a16ae (fallback `b5fr-deliverable`). **AMD check (official `colab.ipynb`, AMD EPYC 7B12, one session, 3 runs of
  100k each, run one after the other, not rotated: indicative):** aa9e056 (previous predict) 15.70 µs → 04a16ae
  (lean predict) **14.73 µs** (×0.938), no failures, accuracy 0.8888 and score 70.42 identical. At 14.73 µs the run
  is below the estimated wall-clock threshold (≈ 15.4 µs, `speed_of_light.json`): on that CPU the 30-min cap,
  not the 60-s budget, would set N, so the Score gain there is ≈ +1 % rather than the +3 % of the latency alone.
