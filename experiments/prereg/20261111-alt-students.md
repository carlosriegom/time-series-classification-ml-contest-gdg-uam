# 20261111-alt-students — students distilled from the teacher beat v1 once their latency is priced

- **Date / author:** 2026-11-11, Alberto Lara García (track B, work orders OB-2 and OB-3, redesigned).
- **Type:** delivery candidates for track B (`baselines/alt_students/model.py`). Nothing in
  `model.py`, `inference/`, `features/` or `artifacts/current/` changes.
- **Hypothesis:** distillation from the teacher T (`20261111-alt-teacher`: dev cross-fit Q 0.578
  vs v1 0.354 at equal latency) yields a deliverable student whose dev `score_hat`, with its OWN
  latency priced, is higher than v1's. Since Score ∝ Q / √t̄, the teacher itself would break even
  with v1 at t̄ ≈ 27.8 × (0.578 / 0.354)² ≈ 74 µs; a student keeps part of the Q gain at a
  fraction of that latency.
- **Mechanism:** (1) per-epoch shift copies (effectively unlimited data; v1 trains on 3 fixed
  copies); (2) soft targets from T carry the class similarity of each sample (more information per
  sample than the label); (3) the CS students add a small learned convolutional reader of the
  z-scored series that the v1 kernel already computes (the teacher and the MiniRocket bound say
  the raw series carries 0/3 signal the summary features miss).

## Arms (2 seeds each: 0 and 1) — grid kept in `configs/alt_students.yaml`
| Arm | Model | Loss |
|---|---|---|
| **S0** | v1 MLP exactly: 77 standardised v1 features → 64 ReLU → 8 | distillation |
| **S0-ce** | same as S0 | labels only (separates distillation from the per-epoch recipe) |
| **CS4_2, CS8_2, CS8_3, CS16_3** | CS(w, n), below | distillation |

**CS(w, n):** input = the 4 z-scored channels exactly as the v1 kernel leaves them in `buf` after
`features_fast` (per channel `fill_fast` + z-score, population sd, sd ≤ 1e-9 → 0). Stem
Conv1d(4 → w, k 9, stride 2, padding 4) + ReLU (256 → 128); then n − 1 blocks Conv1d(w → w, k 9,
dilation 2, stride 2, padding 8) + ReLU (128 → 64 → 32); global mean and max over time → 2w;
concat with the 77 standardised v1 features → Linear(77 + 2w → 64) + ReLU → Linear(64 → 8). No
BatchNorm.

## Recipe (fixed now)
- Data: fit rows of `calib_split(train_idx, 0)` only (`tsclf.alt.teacher.data.load_fit`); calib
  rows are dev and are never seen in training. Student seed s gets the teacher's per-epoch plan
  `Plan("per_epoch", s, 30)` (shift seeds 1000 + e + 1000·s, noise ×U[0.5, 1.6], every 4th epoch
  the clean copy with swaps undone), same `preprocess` as the teacher. The v1 feature
  standardisation (mu/sd) is the teacher's (computed on the clean fit copy).
- Teacher: `artifacts/alt/teacher/teacher_seed0.pt` (best seed of OB-1), eval mode, same device.
  Its logits are computed on the same copy the students see (once per copy, batch by batch: eval
  mode is deterministic, so this equals computing them on the fly inside each training batch).
- Loss: 0.5 · CE(label, class weights for a uniform prior) + 0.5 · τ² · KL(softmax(z_T/τ) ‖
  softmax(z_S/τ)), τ = 2 (S0-ce: the CE term alone, weight 1). No label smoothing.
- AdamW (lr 1e-3, wd 1e-2), cosine schedule over all steps, 30 epochs, batch 256. Init seeded per
  (arm, seed); batch order seeded per (seed, epoch), identical for all arms of a seed. All arms of
  one seed are trained in ONE process on the same copies (the copies are CPU-bound; the students
  are tiny on the GPU). Colab T4, one process per seed, two in parallel.
- No time reversal, no sign flip.

## Inference and latency
- Kernel: one numba call `kernel(series, sample_rate, work) -> int`
  (`tsclf.alt.student.kernel.make_student_predictor`): `features_fast` → convolutions on the
  z-scored `buf` → pooling → MLP → argmax, weights float32 as closure constants, no allocation per
  call, logits in the last 8 slots of `work`. S0 / S0-ce are exported in the v1 `weights.npz`
  format and run with the delivered v1 kernel (`tsclf.inference.load.build_kernel`): same latency
  as v1 by construction (Δ = 0).
- Latency of the CS students: `scripts/alt_student_bench.py` on **Colab CPU, single thread**
  (`bench_predict`, real val_shifted samples, several repeats, rotated order), v1 reference =
  `baselines/v1_ref/model.py` (the v1 kernel the students build on). Δ_k = bench_k − bench_v1 (µs).
- Harness latency model (primary, **additive**): t̄_k = 27.8 + Δ_k µs (27.8 = v1 measured in the
  Colab harness on 10-nov). Sensitivity check (**multiplicative**): t̄_k = 27.8 × bench_k / bench_v1.

## Evaluation and selection (fixed now)
- dev = `tsclf.alt.devset.build_dev()` (calib rows, shift v1 seeds 101–105, hash 5e308d70);
  `dev_report(logits, labels, row_id, t_bar_us = t̄_k)`: decision biases 2-fold cross-fit over
  original rows. Cross-fit numbers only. **test_demo is not used. val_shifted is not read here**;
  it is looked at once, for the selected student only, when it is registered (`make eval`).
- Per arm: mean ± spread (spread = |seed 0 − seed 1|) of Q, a_k, AUC 6v7 / 0v3 and score_hat.
- **Selection rule:**
  1. Best CS arm = highest mean score_hat (additive model). It is preferred over S0 only if
     mean(CS) − mean(S0) > 2 × max(spread(CS), spread(S0)); otherwise the student is S0.
  2. S0 (or the CS arm preferred in 1) is preferred over v1 only if its mean score_hat beats v1's
     dev score_hat **184.1** by > 2 × its spread; otherwise the recommendation stays v1
     (`selected.json` still names the best student, with `"beats_v1": false`).
  3. The multiplicative variant is reported; if it reverses step 1, that is said, but the
     additive model decides.
- Export: the selected student and always S0 → `artifacts/alt/students/<arm>/{weights.npz,
  config.json}`. For selection the biases are cross-fit (above); for the exported artifact only,
  they are refitted on ALL of dev with `fit_coordinate_ascent` at the student's t̄ (the procedure
  of `scripts/train_v1.py`: calib rows, shift v1 seeds 101–105). Seed exported = the better of
  the two on dev score_hat. `baselines/alt_students/selected.json` names it.
- Diagnostics: `experiments/diagnostics/20261111-alt-students.json` (+ `-bench.json`).

## Expectations
- **Expected Δscore_hat (dev, vs v1 184.1):** S0 +1–8 % (Q +2–8 %, Δt̄ = 0); S0 − S0-ce = the
  distillation effect, 0–5 %. CS: Q gain mostly in 0/3 (+0.03–0.08 AUC over S0); net
  Δln Score = Δln Q − ½ Δln t̄, so a CS student needs ≈ +1.8 % Q per Colab µs at 27.8 µs.
- **Expected Δlatency (Colab µs):** S0 0 (same kernel). CS(4,2) roughly +2–6, CS(8,2) +4–10,
  CS(8,3) +5–12, CS(16,3) +15–40 (conv MACs ≈ 4.6k·w + 0.58k·w² per block); the bench decides.
- **Success criterion:** the selection rule above picks a student over v1. Final confirmation
  (outside this experiment): paired bootstrap CI95 of Δscore_hat on val_shifted excludes 0, then
  the A/B of latency in Colab for a CS student.
- **Time budget:** implementation 3 h locally; Colab ≲ 2 h (bench 10 min, training ≈ 45–60 min
  for 6 arms × 2 seeds, finalize 10 min). If over budget: drop CS16_3 seed 1 first.

## Known limits, declared now
1. dev uses our shift model v1, which T and the students train on (other seeds / noise levels).
   The OB-1 test_demo sanity check did NOT confirm T's 6v7 gain (CI includes 0; 0v3 confirmed):
   a student's dev gain on 6/7 is presumed inflated. The per-class a_k are reported so the gain
   can be split into 0/3 and 6/7.
2. 2 seeds only: "2× the spread" is a crude noise estimate.
3. The additive harness model is an assumption (the harness overhead may depend on memory touched
   per call); a CS student needs the Colab A/B before delivery.

## Amendment 1 (11-nov, before any training): the reference is now v2-M4, new family S1
Track A changed `main` before any student was trained: it now delivers **v2-M4** (53 features
generated from the specification in `artifacts/current/config.json`, spec hash `20f265fe…`, MLP
53 → 64 → 8; Colab latency ≈ 25.4 µs). Everything above that says "v1" as the reference is
replaced as follows (this amendment wins where they disagree):

- **Reference on dev** (measured now, `scripts/alt_dev_eval.py --model model.py --t-bar-us 25.4`,
  `results/dev/m4_main.json`): **score_hat 206.2 @ 25.4 µs, Q 0.3794**, a_k 0.702 0.983 0.891
  0.697 0.939 0.924 0.534 0.542, AUC 6v7 0.666, 0v3 0.876. It replaces v1's 184.1 / 0.354 in the
  selection rule and in finalize.
- **Latency model:** additive base **25.4 µs**: t̄_k = 25.4 + Δ_k, Δ_k = bench_k − bench_M4 on
  Colab CPU single thread; the bench baseline is the root `model.py` (M4) and every candidate is
  timed behind the same `predict` wrapper. Multiplicative variant: 25.4 × bench_k / bench_M4.
- **S0 / S0-ce = the M4 MLP:** input = `tsclf.features.v2.features_batch` with the M4 spec
  (exactly what the generated kernel computes), 53 → 64 → 8. Exported exactly like
  `scripts/train_v2.py` (float32-exact W1/W2, `weights.npz` + `config.json` with the spec and its
  hash): S0 drops into `artifacts/current` with no kernel change (Δ = 0 by construction).
- **New family S1(C)** (the one that integrates in minutes): M4 features + C learned filters per
  channel on ch0 and ch1, each a separate `conv_relu_mean` op of `tsclf.features.v2` (on main since
  PR #35) with a single channel: 9 taps, dilation d ∈ {1, 2, 4} assigned round-robin over the C
  filters of a channel, stride 2, no padding, output = mean over the J = ⌊(255 − 8d)/2⌋ + 1 valid
  positions of max(0, bias + Σ_k taps[k] z[2j + k d]), on the v2 z of the channel (fill_channel +
  mean / population sd). Torch twin: `F.conv1d(z[:, c:c+1], w, b, stride=2, dilation=d)` → ReLU →
  mean. Trained end to end with distillation; exported as a v2 spec (M4 spec + the 2C
  `conv_relu_mean` ops appended, taps/bias float32-exact) + weights in the train_v2 layout. Grid
  **C ∈ {2, 4, 8}** (arms S1_2, S1_4, S1_8). Priced in the Colab bench with the generated kernel
  itself (the delivered one).
- **CS(w, n):** side input = the 53 M4 features (instead of v1's 77); needs the track-B kernel
  (not integrable through the generator). Lowest priority: dropped first if Colab time runs short
  (CS16_3, then the rest of CS, seed 1 first).
- **Arms and seeds:** S0, S0-ce, S1_2, S1_4, S1_8, CS4_2, CS8_2, CS8_3, CS16_3 × seeds {0, 1}.
  Teacher, recipe, loss, optimiser and dev are unchanged. The z fed to the convs is
  `tsclf.alt.teacher.data.clean_z` (identical to `tsclf.features.v2.zscore_batch`, checked in a
  test).
- **Selection rule (replaces the one above):**
  1. Best integrable student B = highest mean score_hat (additive) among S1_* ; it is preferred
     over S0 only if mean(B) − mean(S0) > 2 × max(spread(B), spread(S0)). Same test for the best
     CS arm against the winner of this step (CS must beat it by > 2× the larger spread).
  2. The winner of 1 is preferred over M4 only if its mean score_hat beats M4's dev score_hat
     **206.2** by > 2 × its spread; otherwise the recommendation stays M4 (`selected.json` still
     names the best student, `"beats_reference": false`).
  3. The multiplicative variant is reported; the additive model decides.
- **Expected:** S0 Q +1–6 % over M4 (score_hat ≈ 208–219); S1 +0.02–0.05 AUC on 0v3 over S0 at
  ≈ +0.5–1.5 Colab µs (C = 2–8 filters, ~0.1–0.2 µs local each at stride 2); CS: see above, now
  likely dominated by S1 at equal latency.

## Amendment 2 (11-nov, before any training): S1 grid with grouped dilations, ops before sample_rate
Track A put `conv_relu_mean` on main (PR #35) and fuses filters with the same (channel, dilation,
stride ≥ 2), up to 4 per loop (PR #36). Replaces the S1 part of amendment 1:
- **Stride 2 only; dilations grouped per channel** (same list for ch0 and ch1, so equal filters fuse):
  **S1_2** d (1, 2) · **S1_4** d (1, 1, 2, 2) · **S1_8** d (1, 1, 1, 1, 2, 2, 2, 2) ·
  **S1_8w** d (1, 1, 2, 2, 4, 4, 4, 4). 10 arms × 2 seeds in total.
- **Spec format (Carlos):** one op per filter and channel
  `{"op": "conv_relu_mean", "ch": [c], "dilation": d, "stride": 2, "taps": [9], "bias": b}`, taps
  in the order of torch `weight[0, 0, :]`, taps and bias float32-exact, inserted into the M4 spec
  **before the `sample_rate` op**; `features_hash` recomputed with `tsclf.features.v2`. The MLP
  input follows the spec order (52 M4 features, the 2C filter outputs, `sample_rate`); the M4
  features (incl. `sample_rate`) are standardised and folded into W1, the filter outputs are raw.
- **Pricing:** the Colab CPU bench prices every layout with the generated kernel itself
  (`make_predictor_v2` on the spec, random taps). Local reference (Carlos, M3, stride 2, before the
  fusion): C = 2 / 4 / 8 → +0.42 / +0.80 / +1.64 µs. Local Windows laptop (this branch, unfused,
  in-process bench): +0.57 / +1.07 / +2.41 µs; CS4_2 +2.79 µs.
- **Export locations:** S0 → `artifacts/alt/s0/`, best S1 arm → `artifacts/alt/s1/` (both v2
  layout: `weights.npz` + `config.json` with spec and hash, as `scripts/train_v2.py`); a winning
  CS arm → `artifacts/alt/students/<arm>/`. Carlos integrates S0 with a paired val_shifted
  comparison against M4 (same kernel and latency, no A/B).
- Selection rule unchanged (amendment 1); S1_8w is one more S1 candidate in step 1.

## Amendment 3 (11-nov, after the first run, before any warm-start training): warm start from M4
The first run (Result, below) is negative and its diagnosis is that the student recipe under-trains
the MLP (S0 Q 0.332 vs M4 0.379 with M4's own architecture and features). New arms that start
**exactly at M4** remove that confound.

- **Hypothesis:** starting every student at M4's weights and fine-tuning with distillation +
  per-epoch shift copies can only move it away from M4 where that helps the training loss; the
  selection on dev decides whether it helps the Score.
- **Arms (2 seeds each: 0 and 1):**
  - **S0w:** the M4 MLP initialised with M4's weights (`artifacts/current/weights.npz`). The
    student standardises its side features with its own mu/sd (clean fit copy), so
    `fc1.weight = (sd · W1_M4)ᵀ`, `fc1.bias = b1_M4 + mu · W1_M4`, `fc2 = W2_M4`.
  - **S0w-ce:** same start, labels only (isolates distillation).
  - **S1_2w, S1_4w:** the S0w MLP plus the 2·C `conv_relu_mean` inputs of S1_2 / S1_4 (same
    layout, insertion before `sample_rate`); their W1 rows are **zero** (step 0 == M4 exactly);
    taps N(0, 0.1²), bias 0; trained jointly.
  - **CS4_2w:** the S0w MLP plus the 2w pooled CS(4, 2) features with zero W1 rows; conv layers
    with torch's default init.
- **Output bias (decision biases − log prior), decided now:** M4's `b2` folds
  `b2_raw − log prior + decision_log_bias`. The student's `fc2.bias` starts at
  `b2_M4 − decision_log_bias` (M4's uniform-prior logits, the quantity the class-weighted CE of the
  recipe targets) and is **trained** like the rest (8 parameters); the decision biases are then
  refitted on top exactly as now (2-fold cross-fit for selection, all of dev for the export). The
  step-0 check therefore compares `student logits + (b2_M4 − fc2.bias)` with the root `model.py`
  `logits()` of M4 on dev samples: max |Δ| ≤ 1e-4, asserted in every warm run before training.
- **Fine-tuning recipe (fixed now):** AdamW, lr 3e-4 for the MLP (fc1, fc2, including the new
  zero rows of W1), 1e-3 for the new conv parameters (S1 taps/bias, CS convs), weight decay 1e-4,
  cosine to 0 over all steps, 30 epochs of per-epoch shift copies (same plan, teacher, batch order
  and dev as the first run), batch 256, KD α = 0.5, τ = 2, no label smoothing (S0w-ce: CE only).
- **Curve:** dev Q (torch logits, cross-fit biases) of S0w after 0, 5, 10, 20 and 30 epochs.
- **Pricing (no new bench):** the Colab CPU bench of the first run
  (`experiments/diagnostics/20261111-alt-students-bench.json`): S0w / S0w-ce Δ = 0 (same kernel);
  S1_kw = S1_k's price; CS4_2w = CS4_2's price.
- **Selection rule:** unchanged (amendment 1), with S0w in the role of S0 and the same M4
  reference (206.2 @ 25.4 µs).
- **Export:** S0w → `artifacts/alt/s0` (overwrites the first run's S0), best S1w →
  `artifacts/alt/s1`, CS4_2w → `artifacts/alt/students/CS4_2w` (always, as a record); same
  formats. Diagnostics: `experiments/diagnostics/20261111-alt-students-warm.json` (the first run's
  diagnostics are kept); `baselines/alt_students/selected.json` is rewritten by this run.
- **Expected:** S0w ≥ M4 by construction at epoch 0 (dev Q 0.379, score_hat ≈ 206); fine-tuning
  +0–5 % Q (score_hat 206–217); S1_kw / CS4_2w must gain ≥ +5.5 % / +9 % Q over S0w to pay their
  +2.8 / +4.8 µs. Success = the selection rule picks a warm student over M4 (beats 206.2 by > 2×
  its spread).

### Amendment 3b (11-nov, before any warm-start training): scope cut to S0w / S0w-ce
Agreed with track A (Carlos): **S1 and CS are closed.** The Colab CPU bench shows a FIXED cost of
≈ 2–2.5 µs for adding the first convolution op plus a marginal ≈ 0.06–0.16 µs per filter
(S1_2 +2.83 µs with 4 filters, S1_4 +3.07 with 8, S1_8 +4.32 with 16), i.e. ≈ 1–1.5× the M3
per-filter price. The fixed cost alone (≈ +10 % of the harness latency) requires ≈ +5 % Q before any
filter helps: in the harness an S1 student would need a lower CI95 end of its Q ratio vs M4 of
≥ 1.055 to break even; nothing in the first run comes close (best
S1 Q 0.338 vs M4 0.379). This replaces the arm list, selection and export of amendment 3:
- **Arms of this run:** S0w and S0w-ce only, 2 seeds each (the S1_kw / CS4_2w warm start stays in
  the code, tested, but is not trained or exported).
- **Selection (one look at dev):** the rule of amendment 1 restricted to S0w, S0w-ce and the M4
  reference: S0w is the default; S0w-ce replaces it only if its mean dev score_hat beats S0w's by
  > 2 × the larger seed spread; the chosen one is preferred over M4 only if its mean beats M4's dev
  score_hat **206.2** by > 2 × its spread. Same kernel as M4: Δ latency = 0, t̄ = 25.4 µs.
- **Export:** only the chosen S0 variant → `artifacts/alt/s0/` (train_v2 layout: `weights.npz` +
  `config.json` with M4's spec and `features_hash`, W1/W2 float32-exact, decision biases refitted on
  all of dev). If neither beats M4, S0w is exported anyway and `beats_reference: false` is written at
  the top level of the diagnostics and of `baselines/alt_students/selected.json`.
  `artifacts/alt/s1` and `artifacts/alt/students/` are not touched. No `baselines/alt_s0/model.py`
  here (it is on main, PR #41).
- **Deadline:** artifact on the branch before 10:00 on 12-nov; Colab run ≤ 35 min.

## Result (filled after the run, 11-nov; Colab T4 for training, Colab CPU for the bench)
- Diagnostics: `experiments/diagnostics/20261111-alt-students.json` (selection, per-seed numbers),
  `-bench.json` (prices, random weights), `-bench-trained.json` (exported S0/S1). Commit 7f3c131.
- **Colab CPU bench** (Intel Xeon @ 2.00 GHz, 1 thread, 10k calls × 5 rotated rounds, mean µs):
  M4 9.90 · S1_2 12.41 · S1_4 12.97 · S1_8 14.24 · S1_8w 14.34 · CS4_2 14.54 · CS8_2 21.15 ·
  CS8_3 29.58 · CS16_3 78.59. Trained artifacts: M4 10.18 · S0 9.78 · S1 (S1_2) 13.27.
- **Dev, cross-fit, mean ± spread over seeds {0, 1}** (score_hat additive t̄ = 25.4 + Δ;
  "mult" = multiplicative variant; reference M4 Q 0.379, score_hat 206.2, AUC 6v7 0.666, 0v3 0.876):

| Arm | t̄ add (µs) | Q | score_hat add | score_hat mult | AUC 6v7 | AUC 0v3 |
|---|---|---|---|---|---|---|
| S0 | 25.40 | 0.332 ± 0.003 | 180.5 ± 1.6 | 180.5 | 0.646 | 0.856 |
| S0-ce | 25.40 | 0.342 ± 0.004 | 185.9 ± 2.1 | 185.9 | 0.641 | 0.863 |
| S1_2 | 28.23 | 0.330 ± 0.010 | 169.9 ± 5.4 | 160.0 | 0.649 | 0.856 |
| S1_4 | 28.47 | 0.327 ± 0.006 | 167.8 ± 3.0 | 155.2 | 0.640 | 0.860 |
| S1_8 | 29.72 | 0.327 ± 0.000 | 164.2 ± 0.2 | 148.1 | 0.642 | 0.859 |
| S1_8w | 29.90 | 0.338 ± 0.002 | 169.1 ± 1.1 | 152.4 | 0.650 | 0.861 |
| CS4_2 | 30.18 | 0.390 ± 0.003 | 194.4 ± 1.5 | 174.9 | 0.677 | 0.905 |
| CS8_2 | 36.31 | 0.413 ± 0.033 | 187.6 ± 15.0 | 153.4 | 0.690 | 0.912 |
| CS8_3 | 44.46 | 0.434 ± 0.011 | 178.1 ± 4.4 | 136.3 | 0.679 | 0.927 |
| CS16_3 | 94.26 | 0.466 ± 0.006 | 131.4 ± 1.6 | 89.8 | 0.711 | 0.939 |

- **Selection (amendment 1):** best S1 = S1_2 (169.9), does not beat S0 (180.5); best CS = CS4_2
  (194.4) beats S0 by > 2× spread, so the winner is CS4_2; CS4_2 does **not** beat M4's 206.2
  (`beats_reference: false`). The multiplicative variant would pick S0-ce (185.9), also below M4.
- **Decision: REJECT — no arm beats the M4 reference; nothing is adopted.** S0 / S1_2 / CS4_2 were
  exported (`artifacts/alt/s0`, `artifacts/alt/s1`, `artifacts/alt/students/CS4_2`) as records only.
- **Diagnosis (hypothesis, not tested here):** the student recipe is weaker than M4's own recipe.
  S0 has exactly M4's architecture and features and reaches Q 0.332 (S0-ce 0.342) vs M4 0.379, so
  the deficit is the training, not the teacher. Likely under-training: 30 epochs × 72k rows /
  256 ≈ 8.4k AdamW steps with wd 1e-2, vs `scripts/train_v2.py`'s sklearn MLP with ~50k steps on
  3 fixed copies. Distillation did not help at this budget (S0 < S0-ce). Consequently the
  comparisons between arms (S1 vs S0, CS vs S0) are confounded by the recipe: a conv reader has to
  make up for an under-trained MLP. The CS Q gains (0v3 AUC up to 0.94) are real signal but too
  expensive at this Q level.
- **Latency note (reading confirmed by Carlos):** on the Colab CPU, adding the first
  `conv_relu_mean` op has a FIXED cost of ≈ 2–2.5 µs, plus a marginal ≈ 0.06–0.16 µs per
  filter (S1_2 +2.83 µs with 4 filters, S1_4 +3.07 with 8, S1_8 +4.32 with 16), i.e. ≈ 1–1.5×
  the M3 per-filter price. The M3 numbers (+0.42 µs for S1_2) miss the fixed cost, which alone
  (≈ +10 % of the harness latency) needs ≈ +5 % Q before any filter helps.
- Next: amendment 3 (warm start from M4).

## Result of amendment 3b (warm start from M4; Colab T4, seeds run one after the other) — FINAL
`experiments/diagnostics/20261111-alt-students-warm.json`, `…-warm-bench-trained.json` (commit 6ccdda1).
Two seeds in parallel were killed silently after epoch 0 (no traceback; most likely the Colab RAM
limit); rerun with one seed at a time, otherwise identical.

| arm (dev, cross-fit biases) | Q | score_hat @ 25.4 µs | spread (max − min, 2 seeds) | AUC 6v7 | AUC 0v3 |
|---|---|---|---|---|---|
| M4 reference (kernel logits) | 0.3794 | 206.2 | — | 0.666 | 0.876 |
| M4 at step 0 (same weights, refit biases) | 0.3789 | 205.9 | — | | |
| **S0w-ce** (M4 weights, labels only, per-epoch shift) | 0.3830 | **208.1** | 2.19 | 0.665 | 0.878 |
| S0w (M4 weights + distillation) | 0.3600 | 195.6 | 1.30 | 0.657 | 0.868 |

- Step-0 equality with the M4 kernel on all 40 k dev rows: max |Δlogit| 2.3e-5 in every run.
- Latency (Colab CPU, trained artifact, same kernel): S0 10.03 µs vs M4 9.78 µs (noise).
- **Decision: NOT ADOPTED.** S0w-ce is the selection winner (it beats S0w by > 2× spread) but beats
  M4 by +1.9, below 2× its spread (4.4). `artifacts/alt/s0` holds S0w with `beats_reference: false`, as
  fixed in amendment 3b; it must not be integrated. M4 stays the delivered model.
- **What we learned:**
  1. **With α = 0.5, τ = 2, distillation leaves the MLP at 195.6 vs 208.1 without it** (2 seeds, same
     direction, gap ≫ spread). S0w's dev curve: 205.9 (epoch 0) → 181–186 (epoch 5) → 189–193 (epoch 10)
     → 193.5 (epoch 20) → 195–196 (epoch 30). Only S0w logged a curve, so the early dip may partly come
     from the shared fine-tuning recipe, not the KD term. Hypothesis, untested: the 53 summary features
     cannot express what the teacher sees in the raw series. One (α, τ) only.
  2. **The whole fine-tuning without distillation (S0w-ce) gives ≈ +1 % Q** (0.3830 vs 0.3789 at step 0):
     a point estimate within the seed noise (Q spread 0.004), not an isolated effect of per-epoch shift.
  3. The cold run's deficit (S0 Q 0.332) lies in initialisation / optimisation, not capacity: from M4's
     weights the same architecture keeps M4's quality.
- **Track B closed as negative.** Its lasting outputs: the teacher (dev Q 0.578, 0v3 confirmed on
  test_demo), the measured Colab price of convolutions (fixed ≈ 2 µs step + ≈ 0.1 µs per filter, see
  the latency price list (internal note, not included)), the dev tooling and cross-track logits. Most promising follow-up after
  the deadline: remove the fixed cost of the first convolution, which is what closed S1.
