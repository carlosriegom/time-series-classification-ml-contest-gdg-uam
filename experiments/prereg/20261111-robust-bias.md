# 20261111-robust-bias — decision biases fitted for the worst 6/7 shift protect class 6 at ~no nominal cost

- **Date / author:** 2026-11-11, José Carlos Riego. PLAN_V2 OT-4, track A.
- **What it is, in plain words:** the decision biases are 8 numbers added to the network's scores
  before the argmax. Today they are fitted to maximise the Score on `dev` as it is. Classes 6 and 7
  are close to a coin flip, so a small shift of the test towards one of them moves many samples, and
  class 6 is the one closest to the ε floor. Here the biases are fitted to maximise the **worst** Score
  over three versions of `dev`: as it is, with the 6-vs-7 scores shifted by +0.2, and by −0.2 logit.
- **Hypothesis:** for M4 (delivered), biases fitted for the worst case of the 6/7 shifts ±0.2 raise
  the worst-case Score and move a_6 away from the floor, at a nominal cost below 1 %.
- **Mechanism:** the critic measured on v1, E1 and M4 that the 6/7 split sits ≈ 0.27 logit from
  either floor on `val_shifted`, and `test_demo` looked like `val_shifted` shifted by ≈ −0.1 towards 7.
- **Change:** `tsclf.decision.policy.fit_robust_coordinate_ascent(log_u, y, shifts)` = coordinate
  ascent on the biases maximising min over shift vectors of the empirical objective (same grid,
  sweeps and t_bar as `fit_coordinate_ascent`). Shifts: 0; (+δ on class 6, −δ on class 7);
  (−δ, +δ), δ = 0.2. Script `scripts/robust_bias.py` (`configs/decision_v2.yaml` is the flag). Only
  `b2` and `fallback_class` of the artifact change: same kernel, same latency.
- **Evaluation, fixed now (dev, `tsclf.alt.devset`, M4 logits with the stored biases removed):**
  2-fold cross-fit by original row (as `dev_report`): fit nominal and robust biases on one fold,
  evaluate on the other; report pooled nominal score_hat, worst-case score_hat over the 3 shifts, and
  a_6, a_7 in each shift.
- **Adoption rule (PLAN_V2 OT-4, fixed now):** adopt if the cross-fitted worst-case score_hat
  improves and the nominal one falls by < 1 %. Then the robust biases are refitted on all of dev,
  folded into M4's `b2`, registered on `val_shifted` (paired vs `20261111-v2-minirocket-b`: Q-alone
  CI reported, nominal drop must be < 1 % at the point; worst-case over the same ±0.2 shifts reported)
  and `test_demo` looked at once (veto: a_6 or a_7 below 0.30).
- **Expected:** nominal −0.3 to −0.8 %; worst case +3 to +10 %; a_6 margin to the floor up ≈ 0.05.
- **Latency:** 0 (8 floats of b2). No Colab A/B needed: the predict path is unchanged.
- **Limits:** δ = 0.2 is a judgement (between the ≈ 0.1 test_demo offset and the ≈ 0.27 cliff); the
  shift model is a pure logit offset between 6 and 7, not a real distribution shift.
- **Time budget:** ≈ 1.5 h.

## Result (2026-11-11)
- `scripts/robust_bias.py --config configs/decision_v2.yaml` → `experiments/dev/robust_bias.json`.
- **Decision: REJECT** (no change to the delivered artifact).
- Cross-fitted on dev (M4 logits, 2 folds by row):

| biases | nominal score_hat | worst case (±0.2) | a6 / a7 nominal | at +0.2 → 6 | at −0.2 → 7 |
|---|---|---|---|---|---|
| nominal | 201.25 | 176.36 | 0.535 / 0.542 | 0.708 / 0.350 | 0.345 / 0.695 |
| robust | 202.48 | 170.90 | 0.566 / 0.527 | 0.728 / 0.326 | 0.366 / 0.689 |

  Robust vs nominal: nominal +0.61 %, worst case −3.10 % → the rule (worst case up, nominal drop < 1 %)
  fails.
- **Why:** fitted on all of dev, both put b6 − b7 = 0 (the nominal ones equal the biases stored in
  the artifact): M4 is already balanced between 6 and 7, and with symmetric shifts the balanced point
  is already the minimax one. In sample the robust fit gains only +0.8 % of worst case (objective
  5.1453 → 5.1530). Within the folds the two fits differ more (fold 0: nominal b6 − b7 = −0.1, robust
  0.0) and the robust ascent also moves other classes' biases by up to 0.26 logit (critic): the
  cross-fitted −3.10 % is mostly that path noise, not a 6/7 effect. The optimiser is correct (fast
  per-class path equal to the full argmax by brute force on all dev rows; in-sample worst case ≥ the
  nominal one in both folds).
- **Margin to the floor of the delivered M4 (nominal biases, all of dev):** shift ±0.1 → (a6, a7)
  (0.64, 0.42) / (0.46, 0.60); ±0.2 → (0.72, 0.32) / (0.36, 0.67); ±0.27 → (0.76, **0.25**) /
  (0.31, 0.72); ±0.35 → (0.80, 0.19) / (**0.25**, 0.76). The cliff is ≈ 0.27-0.35 logit away on either
  side; test_demo looked ≈ 0.1 off on v1.
- `fit_robust_coordinate_ascent`, `pair_shifts` and `worst_case_objective` stay in
  `tsclf.decision.policy` (tested): useful if a later model is unbalanced between 6 and 7 (e.g. a
  distilled student) — rerun this script on its artifact.
