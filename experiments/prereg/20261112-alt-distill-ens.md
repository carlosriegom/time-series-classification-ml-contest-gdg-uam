# 20261112-alt-distill-ens — distil a seed ensemble of V7e's MLP into the same 60 → 64 → 8 MLP (zero latency)

- **Date / author:** 2026-11-11 23:20 (written before any student is trained), Alberto Lara García.
  Track B, branch `exp/alt-20261112-overnight`. Nothing here touches `artifacts/current` or `model.py`.
- **Base:** V7e recipe (`configs/alt_v7e_ref.yaml` = `configs/model_v2_v7e.yaml`), dev reference seeds 0-4 on this
  machine (`experiments/dev/alt_v7e_ref.json`).
- **Hypothesis:** V7e's MLP is not capacity-limited (H 96 ≈ H 64 on V6, `model_v2_m4h_h96`), so the seed-to-seed
  spread (dev Q sd ≈ 0.003) is variance. An average of K seeds removes part of it; a student with the SAME
  architecture fitted to the ensemble's logits keeps part of that gain at exactly V7e's latency (same kernel,
  same shapes, new weight values). Different from track B's negative KD (`20261111-alt-students`): there the
  teacher was a convolutional net on the raw series that 53 summary features cannot imitate; here the teacher is
  a function of the student's own 60 features, so the student can represent it.
- **Arms (fixed now):**
  - **B0** (gate, not deliverable): mean of the uniform-prior logits of V7e seeds 0-4 on dev → Q_ens.
    **Gate:** if Q_ens / mean Q(seeds) < 1.015, the student arms are not run and the experiment closes negative.
  - **B1** student: sklearn `MLPRegressor` (1 × 64 ReLU, train_v2's adam / batch 512 / lr 2e-3 / alpha 1e-4,
    early stopping, patience 6, max_iter 60) on V7e's standardised training features, target = the ensemble's
    raw logits (mean over seeds of h W2 + b2) centred per row; logits for decisions = output − log(train prior),
    as train_v2. Same float32 folding of W1/W2 as `fit_mlp`. Seeds 0, 1, 2.
  - **B2** as B1, warm-started from V7e seed 0's weights (coefs/intercepts copied before fit). Seeds 0, 1, 2.
- **Statistic (dev, cross-fitted biases, `tsclf.alt.devset.dev_report`):** Q per seed. A student arm is a candidate
  if mean Q > mean Q(V7e ref) + 2·sd_Q(V7e ref)/√5 AND its seed-0 Q > V7e ref seed-0 Q. Best by mean Q.
- **Confirmation:** export the candidate's seed 0 with V7e's spec and kernel_options to `artifacts/alt/distill`
  (decision biases on all of dev, as train_v2) + wrapper `baselines/alt_distill/model.py`; register val_shifted +
  test_demo once vs the V7e reference run on this machine (`20261112-ref-windows`). **ADOPT if the CI95 of the
  paired Q ratio lies above 1** and the test_demo veto (any a_k < 0.30 or Q ratio − 1 < −10 %) does not fire.
  No Colab A/B: identical generated kernel source (checked by a test), only weight values change.
- **Expected:** B0 +1.5 to +3 % Q; students +0.5 to +2 %. Latency 0.
- **Risks:** gains of 1 % are near the val_shifted CI width (±2 %); the student learns the ensemble's errors on our
  shift model as well as its signal.
- **Time budget:** ≈ 1.5 h.

## Result (filled after the run)

## Amendment 1 (2026-11-11 23:40, after B0 and B1, before B3/B4 are written or run)
- **Observed so far:** B0 passes the gate (dev Q 0.5798 vs teachers' mean 0.5518, ×1.051; AUC 6v7 0.808 → 0.826).
  **B1 fails:** Q 0.5490 (0.5527, 0.5429, 0.5513) < threshold 0.5546, AUC 6v7 0.794: MSE on all eight logits
  spends the student on the large negative logits of implausible classes, which never decide. B2 (prereg'd) is run
  unchanged (a bug in the warm start — `partial_fit` refuses early stopping — was fixed; no rule changed).
- **New arms (torch, `[train]` extra; same 60 → 64 → 8 ReLU MLP on the same standardised features, folded and
  rounded to float32 exactly like `fit_mlp`; Adam lr 2e-3 with cosine decay to 0, batch 512, 30 epochs, weight
  decay 0, no early stopping, so no validation rows are needed; seeds 0, 1, 2):**
  - **B3** soft-target cross-entropy to the ensemble's softmax (T = 1) of the mean raw logits of seeds 0-4.
  - **B4** control: the same optimiser and schedule with the hard labels (cross-entropy). Separates the effect of
    the soft targets from the effect of the schedule (cosine decay averages out part of the seed noise).
- **Rule unchanged:** candidate if mean Q > 0.5546 (= mean + 2·sd/√5 of the five teachers) and seed-0 Q > 0.5529;
  best candidate by mean Q; confirmation as above (val_shifted CI95 of Q ratio above 1 + test_demo veto).

## Result of amendment 1 and confirmation of B3 (2026-11-11 23:55)
- **Dev (3 seeds; `experiments/dev/20261112-alt-distill-ens_B3_B4.json`):** B3 Q **0.5649** (0.5650, 0.5660, 0.5638)
  → candidate; B4 (control) 0.5557 (0.5555, 0.5546, 0.5568) → also above 0.5546 but below B3. B2: not run — the
  sklearn warm start fails a second time (`validation_scores_` is None after `partial_fit`); given B1's failure
  mode it is dropped, not fixed.
- **Confirmation (B3 seed 0 = `artifacts/alt/distill`, run `20261112-alt-distill-ens`, vs `20261112-ref-windows`,
  same machine, `student_gate.q_ratio_ci`, 5000 resamples):** val_shifted **Q ratio 1.0121, CI95 [0.9944, 1.0310]
  → does not pass** (AUC 6v7 0.824 → 0.823, 0v3 0.952 → 0.952). test_demo (once): ×1.095 [0.972, 1.252], no veto.
  **Decision: REJECT B3 (not confirmed).**
- **Why dev overstated it:** the rule compared with the mean of this machine's five V7e seeds (0.5518); the DELIVERED
  V7e (seed 0 trained on the Mac) scores dev Q **0.5588** here, above every local seed (max 0.5545). Against it B3 is
  ×1.011 on dev, the same as on val_shifted. Ensemble curve (dev, local seeds): K = 1 0.5518, 2 0.5693, 3 0.5753,
  5 0.5798 (×1.038 vs the delivered model). B3 agrees with the 5-ensemble's argmax on 96.0 % of dev rows (one seed:
  94.5 %): the student captures about a third of the gap.

## Amendment 2 (2026-11-11 23:58, before B5/B6 are written or run)
- **Reference for selection from now on:** the delivered V7e's dev Q **0.5588** (not the local seeds' mean).
  Candidate if mean Q > 0.5588 + 2·0.0031/√5 = **0.5616** AND seed-0 Q > 0.5588 AND val_shifted CI95 of the Q ratio
  vs `20261112-ref-windows` above 1 (as before) + test_demo veto.
- **Mechanism (Beyer et al., CVPR 2022, "Knowledge distillation: a good teacher is patient and consistent"):** the
  student matches the teacher better with much longer schedules and when the teacher labels, on the fly, the SAME
  augmented inputs the student sees ("function matching", mixup). Our teacher is a function of the 60 features, so
  it can label any point of feature space, e.g. mixtures of two training rows, at no data cost.
- **Arms (torch; teachers = the five local V7e seeds evaluated on the fly in float32; student 60 → 64 → 8 as before;
  Adam lr 2e-3, cosine to 0, batch 512; seeds 0, 1, 2):**
  - **B5** patience: as B3 but 100 epochs.
  - **B6** B5 + function matching: in every batch, half of the rows are replaced by mixtures
    x = λ x_i + (1 − λ) x_j (partner j = a random permutation of the batch, λ ~ U(0, 1) per row, mixed in raw
    feature space, which is the same mixture in standardised space); target = the ensemble's softmax at x.
- **Best of B5/B6 by mean dev Q; one val_shifted + test_demo registration for it only.**

## Result of amendment 2 (2026-11-12 00:25)
- **Dev (3 seeds; `experiments/dev/20261112-alt-distill-ens_B5.json`, `_B6.json`):** B5 Q **0.5698** (0.5669,
  0.5705, 0.5718; AUC 6v7 0.818), B6 0.5676 (0.5681, 0.5692, 0.5654). Both pass (threshold 0.5616, seed 0 > 0.5588);
  **B5 is the best** (function matching did not add to patience here).
- **Confirmation (B5 seed 0 = `artifacts/alt/distill_b5`, wrapper `baselines/alt_distill_b5/model.py`; run
  `20261112-alt-distill-b5` vs `20261112-ref-windows`, same machine, 5000 paired class-stratified resamples):**
  val_shifted **Q ratio 1.0194, CI95 [1.0017, 1.0377] → passes**; a_k 0.780 → 0.801, 0.985 → 0.993, 0.914 → 0.902,
  0.859 → 0.843, 0.949 → 0.960, 0.965 → 0.964, **0.661 → 0.696**, 0.694 → 0.679; pair AUC 6v7 0.824 → 0.827, 0v3
  0.952 → 0.953. test_demo (once): Q ratio 1.005 [0.888, 1.140], a_k 0.72 0.98 0.98 0.84 0.98 0.92 0.64 0.58 → no veto.
- **Decision: candidate ADOPTABLE at zero latency** (identical generated kernel: `tests/test_alt_distill.py`), to be
  decided by the team at the 12-nov handover (artifacts/current is not touched here). Expected Score ≈ ×1.02.
- **Caveats, stated plainly:** (1) this is the SECOND val_shifted look of this experiment (B3 was the first, not
  confirmed); with two looks a Bonferroni 97.5 % interval would likely touch 1, so the evidence is "passes narrowly",
  like V7r's (×1.023 [1.003, 1.043]). (2) Arms B1-B6 were selected on dev; the dev effect vs the delivered model
  (seed 0 +1.5 %, mean +2.0 %) matches val_shifted (+1.9 %). (3) test_demo is flat (+0.5 %, n = 400).

## Amendment 3 (2026-11-12 00:30, before the run): lever F on top of B5
- **Arm B5-F:** B5 with teachers (five seeds) and student trained on fit + val rows (`--extra-val`, the copies of
  `train_v2 --extra-val`). val_shifted cannot judge it (built from the val rows); dev (calib rows) still can.
- **Rule:** candidate if mean dev Q (3 seeds) > B5's 0.5698 + 2·sd_B5/√3 (sd 0.0026 → **0.5728**) AND seed-0 Q >
  B5 seed 0 (0.5669). If so: export seed 0 to `artifacts/alt/distill_b5f` + wrapper, test_demo once as a veto
  only. Offered to the team as an unverifiable option (as M4-F was), never adopted on this evidence alone.

## Result of amendment 3 (2026-11-12 00:35)
- **B5-F dev (3 seeds, `experiments/dev/20261112-alt-distill-ens_B5_extra_val{,_s1,_s2}.json`):** teachers on fit +
  val: ensemble Q 0.5868 (×1.051 over their mean 0.5583); student Q 0.5693, 0.5731, 0.5700 → **mean 0.5708 <
  0.5728 → not a candidate** (seed 0 0.5693 > 0.5669, but the mean rule fails). The val rows add ≈ +0.2 % on top of
  distillation. **Decision: REJECT B5-F; B5 stays the only candidate of this experiment.**

## Critic review (2026-11-12 00:50): APPROVE WITH NOTES — corrections
- **What the teachers are:** five seeds of V7e's RECIPE retrained on this Windows laptop (`train_v2.fit_mlp`, seeds
  0-4), not the delivered V7e weights (the same seed gives a different MLP across platforms: sklearn / BLAS numerics;
  max |ΔW1| vs `artifacts/current` ≈ 88). Wording "ensemble of itself" elsewhere means "of its recipe". The features
  are not the cause: `scripts/alt_feature_parity.py` finds the default kernel variant (op by op) and the delivered
  variant bit-identical in float32 on 3000 dev rows (max |diff| 2e-15), and the cache equal to them.
- **Where the gain is (and is not):** val_shifted ×1.0194 [1.0017, 1.0377]; with a Bonferroni 97.5 % interval for
  the two looks [0.9993, 1.0407] — it touches 1. **`val` (no shift; keeps the train-only channel swaps of classes
  6/3): ×0.999 [0.983, 1.015].** B5 trades class 7 for class 6: a_6 / a_7 val_shifted 0.661 / 0.694 → 0.696 / 0.679,
  val 0.696 / 0.736 → 0.730 / 0.691, test_demo 0.68 / 0.54 → 0.64 / 0.58. **Realistic expected Score change: 0 to
  +2 %, with little downside** (no class approaches the ε floor; fresh noise draws 5 / 5 above 1, mean ×1.016).
- **Latency:** identical generated code (test); no NaN / denormals / zero weights; only `if h > 0` depends on the
  values (active hidden units 0.508 → 0.535 of 64: ≈ ns). The local bench difference (8.14 vs 7.15 µs) is load noise
  and must not be quoted as a gain.
