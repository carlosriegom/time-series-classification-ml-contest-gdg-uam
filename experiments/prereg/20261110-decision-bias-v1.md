# 20261110-decision-bias-v1 — refitting the v0 decision biases on a shift-v1 hold-out lifts class 6 off the ε floor

- **Date / author:** 2026-11-10, José Carlos Riego.
- **Hypothesis:** the per-class decision biases of model v0 were fitted on a hold-out perturbed
  with the shift **v0**, which kept the class-6 shortcuts. Refitting only those 8 biases (network
  untouched) with the score-optimal policy on the same hold-out perturbed with the shift **v1**
  raises score_hat on `val_shifted` v1 above 26.6, with a paired CI95 of Δscore_hat that excludes
  0, at zero latency cost.
- **Mechanism:**
  - On `val_shifted` v1, model v0 has a_6 = 0.137 and a_7 = 0.693. Without abstention a class
    term is at the floor ε when a_k < λ/(1+λ) = 0.248, so T_6 = ε and the Score is multiplied
    by ≈ 0.3.
  - Classes 6 and 7 are barely separable with these features (EDA: AUC 0.63), so a_6 + a_7 is
    roughly constant (≈ 0.83) and the biases only choose how to split it. The Score wants the
    split balanced: 0.41 / 0.41 gives T_6·T_7 ≈ 190× the current product, i.e. ≈ ×1.9 on the
    Score after the 1/8 power.
  - The current biases (all within ±0.16) were fitted where class 6 looked easy (calib a_6 =
    0.56 with shift v0), so they never had to trade class 7 for class 6.
  - Classes 0, 4 and 5 (a_k 0.42-0.53) have large marginal weights W_k too, so the refit may
    move them as well.
- **Minimal change (inference code untouched; only 8 numbers of `b2` and the fallback class):**
  - `configs/decision_v1.yaml` is the flag; `scripts/refit_decision.py --config …` reads
    `artifacts/current`, refits and rewrites `weights.npz` (only `b2`), `config.json` and
    `MODEL_CARD.md`.
  - Helpers in `src/tsclf/decision/refit.py` (numpy only) and `tsclf.data.splits.calib_split`
    (the calib split of `train_v0.py`, factored out so both scripts share it).
  - Fast tests: the calib split is unchanged, the refold of `b2` is exact, and `Model.predict`
    agrees with the numpy policy on the refitted artifact.

  Design, fixed now (one fit, no variants):
  1. **Rows:** the 7 999 calib hold-out rows of `train_v0.py` (10 % of the train split, seed 0).
     They were never used to fit the network and are disjoint from `val`.
  2. **Guard, before any fit:** with the shift v0 (seed 200) the script must reproduce
     `calib_shifted_a_k` of `artifacts/current/config.json` to 4 decimals. This proves the rows
     and the reconstruction of the logits are the original ones. It does not touch
     `val_shifted` or `test_demo`.
  3. **Perturbation:** `apply_shift_v1` with the parameters of `configs/shift_v1.yaml` and
     seeds 101-105 (5 independent draws of the same rows, pooled: 39 995 rows). `val_shifted`
     uses seed 1 on other rows.
  4. **Logits:** uniform-prior logits = network output with the old biases subtracted
     (`b2 − decision_log_bias`), computed with the numba feature kernel + numpy MLP.
  5. **Fit:** `fit_coordinate_ascent` (grid −4…4 step 0.1, ≤ 4 sweeps, T = 1, no abstention:
     the kernel has no abstention path), `t_bar` = 42.0 µs (the registered Colab estimate of
     v0; it sets where ε binds).
  6. **Export:** `b2 ← b2 − b_old + b_new`; `fallback_class` = class with the largest W_k on
     the pooled calib rates (CLAUDE.md §7). Nothing else changes.
- **Expected Δscore_hat:** Δln Score = Δln Q (no latency term). From the 6/7 rebalancing alone
  ≈ ×1.9; with the other weak classes ×1.8-2.6, i.e. score_hat ≈ 48-70 (from 26.6). Expected
  a_6 ≈ 0.35-0.45 and a_7 ≈ 0.40-0.50 on `val_shifted`.
- **Expected Δlatency:** 0 µs (same kernel, same array shapes, 8 different floats). Checked
  with `make bench` on the v0 artifact and on the refitted one in the same session; any
  difference within the repeat-to-repeat spread is noise.
- **Success criterion:** paired bootstrap CI95 of Δscore_hat on `val_shifted` v1 (hash
  `e80d63bc`) excludes 0 and is positive, new run vs `20261105-v0-mlp-features`
  (`scripts/compare.py`, every N_max scenario). Both runs use the same kernel, so the paired Δ
  is also reported with one common latency (pure Q effect). Secondary, descriptive: a_k before
  and after, min_k T_k, and whether a_6 > 0.248.
- **`test_demo`, looked at once** (`evaluate.py --final`, at registration; no second fit after
  seeing it):
  - report a_k, score_hat and the paired Δ vs v0 (25.7 on `test_demo`);
  - it is a sanity check, not a selection criterion: with 50 samples per class a_k has
    ± 0.14 (95 %);
  - veto rule, fixed now: if score_hat on `test_demo` is lower than v0's (point estimate), the
    decision is not ADOPT even if the primary criterion passes; it becomes ITERATE with a new
    id.
- **Decision rule:** ADOPT if the primary criterion passes and the veto does not fire; REJECT if
  the paired CI95 includes 0 or is negative; ITERATE (new id) if the veto fires.
- **Known limits, declared before the run:**
  1. **Same shift model on both sides.** The calib rows and `val_shifted` are different rows
     and different draws, but they share the v1 parameters. `val_shifted` is therefore
     in-distribution for the fitted biases (limit 6 of the shift-v1 prereg): the estimate is
     optimistic by however much v1 misrepresents the test.
  2. **`test_demo` is not independent** either: the v1 parameters were estimated from its 400
     samples (limit 1 of the shift-v1 prereg). The veto can catch a gross failure, not confirm
     the size of the gain.
  3. **Bias of v1 on classes 6/7.** Cross-fitting found a_6 0.147 on v1 vs 0.215 on the unseen
     test half, and a_7 0.694 vs 0.617 (limit 4). Biases fitted on v1 may push towards class 6
     more than the test needs. The risk is asymmetric in our favour: a class at ε costs ×0.3,
     an overshoot costs little while a_7 stays well above 0.25.
  4. **Shortcuts stay in the network.** The refit only moves the decision boundaries of a model
     that still uses `level`; it does not make classes 6/7 more separable. Features v1 is a
     separate experiment and will need its own biases.
  5. **Pooled draws are not independent rows:** the 5 draws share the 7 999 underlying samples,
     so pooling reduces the noise of the shift draw, not the sampling noise of the rows.
- **Deviations from /experiment:**
  - Branch `exp/20261110-decision-bias-v1` comes from `exp/20261110-shift-v1` (PR #8, open),
    not from `main`: it needs `val_shifted` v1 and `tsclf.data.shift_v1`.
  - No `sota-researcher`: the policy is already in the repo (`tsclf.decision.policy`, used by
    `train_v0.py`); only its calibration data changes.
  - The comparator is the registered v0 run (same machine, same `val_shifted` hash), not a
    fresh evaluation: the refit overwrites `artifacts/current` on this branch. Latency is
    re-benched on the v0 artifact before the refit.
- **Time budget:** ≈ 1.5 h (implementation 35 min, runs 15 min, critic and fixes 25 min, docs
  15 min).

## Result (2026-11-10)
- Run: `experiments/runs/20261110-decision-bias-v1.json` (sha 306fe38); figure
  `experiments/figs/20261110-decision-bias-v1.png`.
- **Decision: ADOPT.** The primary criterion passes and the `test_demo` veto does not fire.
  The refitted artifact is the new `artifacts/current`.

| `val_shifted` v1 (hash `e80d63bc`) | v0 | refitted biases | paired Δ [CI95] |
|---|---|---|---|
| score_hat, `compare.py` (each run with its own bench) | 26.62 | 51.44 [32.64, 78.88] | +24.82 [+14.98, +41.27], IMPROVEMENT in the 3 N_max scenarios |
| score_hat, one common latency (44.57 µs) | 25.95 | 51.44 | +25.50 [+23.06, +27.88], ×1.98 |
| min_k T_k | 0.01 (class 6 at ε) | 13.4 (class 7) | |
| accuracy | 0.606 | 0.613 | |

| a_k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `val_shifted`, v0 | 0.533 | 0.975 | 0.830 | 0.623 | 0.515 | 0.416 | 0.137 | 0.693 |
| `val_shifted`, refitted | 0.572 | 0.974 | 0.877 | 0.589 | 0.465 | 0.446 | 0.428 | 0.401 |
| `test_demo`, v0 | 0.50 | 0.98 | 0.86 | 0.60 | 0.56 | 0.42 | 0.22 | 0.62 |
| `test_demo`, refitted | 0.56 | 0.98 | 0.88 | 0.56 | 0.50 | 0.48 | 0.44 | 0.34 |
| biases, v0 | −0.0625 | −0.1625 | 0.1375 | −0.0625 | 0.0375 | 0.0375 | −0.0625 | 0.1375 |
| biases, refitted | −0.025 | −0.125 | 0.675 | −0.225 | −0.325 | −0.225 | 0.475 | −0.225 |

- **Against the expectations:** score_hat 51.4 (expected 48-70), a_6 0.428 (0.35-0.45), a_7
  0.401 (0.40-0.50, at the lower edge). Calib, in-sample: ×2.09 (×2.05-2.17 per shift draw).
- **The gain is the 6/7 split, not better separation.** On `val_shifted` class 6 goes to
  (6, 7) with rates (0.428, 0.362) and class 7 with (0.397, 0.401): the network barely tells
  them apart, and the biases set the odds of a coin. The same holds for classes 4/5.
- **Latency:** unchanged. Bench of the v0 artifact in the same session, before the refit:
  7.06 µs; refitted: 7.02 µs (registered), 6.94 and 6.82 µs. Colab estimate 44.6 µs. The
  registered v0 run had 6.62 µs: that 6 % is session-to-session noise of the same kernel, and it
  is why the common-latency row is the cleaner reading (the `compare.py` row is conservative).
- **`test_demo` (looked at once):** score_hat 25.70 → 49.19 [17.29, 82.69], accuracy 0.595 →
  0.593. Paired Δ +23.5 [−16.6, +43.5], p(Δ ≤ 0) = 0.17: NOISE with n = 400, same direction.
  The veto (score_hat below v0) does not fire.
- **Clean `val`:** 137.4 → 105.7 (a_7 0.697 → 0.392). Expected: on clean data class 6 keeps
  its shortcuts, so moving decisions towards it only costs class 7. The test is not clean.
- Harness smoke (10 s budget, `val_shifted`): 20 006 samples, no exception, invalid or timeout.

### Limits and risks after the run
1. **The cliff moved to class 7 and is closer in the test than in `val_shifted`.** The premise
   of limit 3 ("a_7 stays well above 0.25") does not hold on `test_demo`: a_7 = 0.34 with
   n = 50, about 9 % binomial probability of a true value below the floor 0.248. Sweep by the
   critic on `val_shifted` (b_7 += d, b_6 −= d): the fit sits midway between the two cliffs
   (±0.27 logit; d = −0.25 gives a_7 = 0.256 and ×0.71, d = −0.30 gives ×0.47). `test_demo`
   looks like `val_shifted` at d ≈ −0.1, consistent with the cross-fitted bias of v1, so the
   margin in the test is ≈ 0.17 logit. If class 7 fell to ε the Score would be ×0.47-0.48 of
   this run, i.e. about v0 (26.6 / 51.4 = 0.52), not below it.
2. **Not recentred on purpose.** Shifting the 6/7 split by d ≈ +0.1 would be tuning on
   `test_demo`, and it loses on `val_shifted` by construction, so §6 could not validate it.
   Follow-up for the next bias fit (features v1, new id): a pre-registered robust objective,
   e.g. the mean log-score under logit offsets of ±0.2 on each confusable pair.
3. **The CIs do not include the shift-model uncertainty**, which dominates: calib and
   `val_shifted` share the v1 parameters, and those come from `test_demo` (limits 1-2 above).
   The sign has support that does not depend on v1: v0 already has class 6 at ε on `test_demo`
   (a_6 = 0.22).
4. `t_bar` in the objective does not matter here: the critic got identical biases with 20, 42,
   52 and 100 µs.

### Review (critic): APPROVE, recommendation ADOPT
- No leak: calib ∩ val = calib ∩ fit = ∅, no duplicated series across them, and sklearn's
  early stopping only splits the fit rows. Fit, guard, idempotence and the paired Δ were
  reproduced independently from the original artifact; refold residual ≤ 3e-16.
- Addressed after the review (weights and `config.json` unchanged, byte for byte):
  - the test promised above (`Model.predict` = numpy policy on the delivered artifact) was
    missing; added to `tests/test_refit.py`;
  - `MODEL_CARD.md` now gives the two-step retrain recipe (`train_v0.py` alone restores the
    shift-v0 biases);
  - a repeated refit keeps the original `calib_a_k_before`.
- Recorded, not fixed here: `scripts/submit_check.sh:30` fails on macOS/Linux (`VPY` unbound
  under `set -u`; pre-existing, also on `main`) → separate `fix/` PR before the deadline.

### Deviations from the pre-registration
- `make bench` on the refitted artifact was run twice by the eval-runner (truncated output);
  both numbers are above.
- The `Model.predict` parity test was written after the run (see the review).
