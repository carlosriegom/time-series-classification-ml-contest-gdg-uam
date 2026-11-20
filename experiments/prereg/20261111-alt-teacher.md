# 20261111-alt-teacher — a convolutional teacher on the raw series + v1 features beats v1 on dev

- **Date / author:** 2026-11-11, Alberto Lara García (track B, work order OB-1).
- **Type:** training-side measurement of the ceiling (and a distillation target). Not a delivery
  candidate: nothing in `model.py`, `inference/`, `features/` or `artifacts/current/` changes.
- **Hypothesis:** an end-to-end convolutional network on the cleaned, z-normalised series, with
  the 77 v1 features as a side input and a fresh shift v1 copy every epoch, separates 6/7 and/or
  0/3 clearly better than the delivered v1 MLP, at equal latency (t̄ = 27.8 µs for both).
- **Mechanism:** (1) v1 is data-limited (AUC 6v7 +0.034 from 30k to 72k rows) and trains on 3
  fixed copies; a new shift draw per epoch gives effectively unlimited data. (2) A linear reader
  of the raw series (MiniRocket bound, 20261110) found +0.056 AUC on 0v3 over v1; a non-linear
  end-to-end reader on all fit rows should find at least that. (3) The side input makes
  T ≥ v1 by construction (up to optimisation noise).
- **Model T-small (fixed now):** input (4, 256) = per channel `fill_fast` (v1 cleaning) then
  z-score with mean / population sd (constant channel → 0); 3 Inception-style blocks, each =
  4 parallel Conv1d (kernel 9, dilations 1, 2, 4, 8, 8 channels each → width 32, "same" padding),
  BatchNorm, ReLU, residual when shapes match (blocks 2 and 3); global mean + max pooling (64);
  side input = 77 v1 features (`features_batch`, standardised with fit-row mean/sd) +
  `sample_rate` → Linear 64 + ReLU; concat (128) → Linear 128 + ReLU → 8 logits.
- **Recipe (fixed now):** fit rows of `calib_split(train_idx, 0)` only (calib rows = dev, never
  seen). Epoch e (0-based) of model seed s: if e % 4 == 3 the clean copy
  (`remove_channel_swaps`), else `apply_shift_v1` with the `configs/shift_v1.yaml` params, noise
  scale × f, f ~ U[0.5, 1.6] (RNG seeded by s), shift seed 1000 + e + 1000·s (s ∈ {0, 1}: seeds
  1000–1029 and 2000–2029, all distinct from 1 and 101–105). Cross-entropy with class weights
  for a uniform prior, label smoothing 0.05, AdamW (lr 1e-3, wd 1e-2), cosine schedule over all
  steps, batch 256, 30 epochs (20 if one epoch > 3 min; stop and move to Colab if > 6 min),
  `torch.set_num_threads(8)`, numpy / torch / python RNGs seeded. No time reversal, no sign flip.
- **Arms:**
  - **T** (main): seeds 0 and 1.
  - **A1** (no side input, raw series only): seed 0.
  - **A2** (no per-epoch shift: the v1 recipe's 3 fixed copies, clean + noise ×0.6 seed 301 +
    ×1.4 seed 302, cycled over the epochs): seed 0.
- **Evaluation:** `tsclf.alt.devset`: `build_dev()` (calib rows, shift v1 seeds 101–105), teacher
  logits with the same preprocessing → `dev_report(logits, labels, row_id, t_bar_us=27.8)`;
  cross-fit numbers only. `val_shifted` and `test_demo` are not read.
- **Reference (v1 of main on dev, cross-fit):** score_hat 184.1 @ 27.8 µs, Q 0.3544,
  a_k 0.663 0.984 0.909 0.671 0.922 0.910 0.518 0.536, AUC 6v7 0.641, 0v3 0.841.
- **Gate G1 (PLAN_ALT §5 OB-1):** T (mean of its 2 seeds) beats v1 on dev by **≥ 5 % in Q**, **or**
  by **≥ +0.03 AUC on 6v7**, **or** by **≥ +0.05 AUC on 0v3**, each by more than **2× the
  seed spread** (spread = |seed 0 − seed 1| of that metric).
  - Pass → OB-2 (distilled S0) and OB-3 (S1, only if the pass is on 0/3 or 6/7).
  - Fail → the ceiling is where v1 is for that pair; tell track A to stop investing there; OB-2
    continues with "teacher = labels" (the per-epoch shift recipe).
- **Expected Δscore_hat:** none delivered (teacher not shipped). Expected on dev at equal
  latency: Q +3–10 %, mostly from 0/3; 6/7 +0.00–0.03 AUC.
- **Expected Δlatency:** n/a (training only).
- **Deliverables:** best-seed weights `artifacts/alt/teacher/teacher_seed<k>.pt` (< 5 MB) +
  `config.json`; `teacher_logits.npz` (float16 logits on the fit rows for 6 copies: clean + shift
  seeds 2001–2005 at noise factors 0.6, 0.8, 1.0, 1.2, 1.4; seeds, factors and row indices
  stored inside; ≤ 10 MB). Note: 2001–2005 coincide with epoch seeds of model seed 1; harmless,
  the logits are a distillation target on training rows, not a selection set.
- **Time budget:** 3.5 h wall time in total (8 CPU threads locally).
- **Known limits, declared now:** (1) one architecture and one recipe, not the Bayes limit;
  (2) dev uses our own shift model v1 (the teacher trains on it too, at other seeds and noise
  levels); (3) 2 seeds only, so "2× the spread" is a crude noise estimate.

## Result (filled after the run)
- Diagnostics: `experiments/diagnostics/20261111-alt-teacher.json`
- **Status: PARTIAL — only T seed 0 ran** (30 epochs, 55 s/epoch, 28 min wall). T seed 1, A1 and
  A2 are pending (stopped because the machine had to be shut down; how to resume:
  an internal resume note).
- T seed 0 on dev (cross-fit, @ 27.8 µs): Q **0.588** (v1 0.354, **+66 %**), score_hat **305.3**
  (v1 184.1), a_k 0.784 0.995 0.964 0.869 0.956 0.936 0.708 0.694 (min 0.694, v1 0.518),
  AUC 6v7 **0.823** (v1 0.641, +0.18), AUC 0v3 **0.948** (v1 0.841, +0.11).
- **Gate G1: PRELIMINARY PASS on one seed**, on all three criteria and by 3–13× the thresholds.
  The "> 2× seed spread" condition **cannot be checked** without seed 1; with margins this large
  it would take a seed spread of 0.09 AUC / 0.12 in Q to flip it, which is implausible but
  unverified. Not yet known where the gain comes from (A1 / A2 pending).
- Caveats: dev uses our own shift model v1, which the teacher also trains on (other seeds and
  noise factors); the gain over v1 may partly be "fitting shift v1" rather than the real test
  shift — the A2 ablation and, later, val_shifted / test_demo will tell. No duplicate check
  between fit and calib rows was done here.
- Deliverables: `artifacts/alt/teacher/teacher_seed0.pt` (0.18 MB), `config.json`,
  `teacher_logits.npz` (6.3 MB; 6 copies × 71 995 fit rows × 8, float16; argmax accuracy on the
  copies 0.93 clean, 0.88–0.92 shifted — these are training rows, not a selection metric).
- Decision: ITERATE — run T seed 1 to confirm G1, then A1/A2; OB-2 (distilled S0) can start
  from `teacher_logits.npz`.

## Amendment (11-nov, before looking): one-time sanity check on test_demo
The seed-0 gain on dev (Q +66 %, AUC 6v7 +0.18) is far above the MiniRocket bound (6v7 ≈ 0.67).
dev and the training copies are both built from the train file with our shift model, so a
train-file artefact would inflate both; test_demo (n = 400, ~50 per class) is the only sample of
the real test distribution. Declared now, before any look:
- `scripts/alt_teacher_sanity.py --run T_s0`, run ONCE on the existing seed-0 teacher (and once
  more on the final best seed); recorded in `experiments/diagnostics/20261111-alt-teacher-test-demo-<run>.json`.
- Metric: pair AUCs 6v7 and 0v3, teacher vs the delivered v1, paired bootstrap CI95.
- Reading, fixed now: if the teacher's 6v7 AUC on test_demo is not above v1's (CI95 lower bound
  ≤ 0), the dev gain on 6v7 is presumed to be a train-file artefact: stop OB-2/OB-3 on 6v7 and
  investigate the leak before spending more compute. 0v3 likewise. test_demo is never used to
  select or tune anything.
- The remaining arms (seed 1, A1, A2) move to Colab GPU (`--device auto`); all four arms are
  re-run there so the seed spread is not confounded with CPU vs GPU numerics.

### Sanity result, seed 0 (laptop CPU run, 11-nov 11:10) — `experiments/diagnostics/20261111-alt-teacher-test-demo-T_s0.json`
| test_demo (n = 400) | accuracy | AUC 6v7 | AUC 0v3 |
|---|---|---|---|
| v1 delivered | 0.740 | 0.646 | 0.835 |
| teacher seed 0 | 0.835 | 0.710 | 0.955 |
| Δ, paired CI95 | | [−0.061, +0.194] | [+0.048, +0.199] |

Reading, by the rule fixed above: **0v3 confirmed** on the real test distribution (CI > 0; recall
a_0 0.66 → 0.74, a_3 0.64 → 0.92). **6v7 not confirmed** (CI includes 0; point +0.06 vs +0.18 on
dev): the dev gain on 6v7 is presumed inflated; OB-2/OB-3 do not invest in 6v7.

## Final result (Colab T4 GPU, all four arms; commit 5ff32ab) — supersedes the preliminary one above
`experiments/diagnostics/20261111-alt-teacher.json` (status: complete; best T seed: 0).

| arm (dev, cross-fit biases) | Q | score_hat @ 27.8 µs | AUC 6v7 | AUC 0v3 | min a_k |
|---|---|---|---|---|---|
| v1 reference | 0.354 | 184.1 | 0.641 | 0.841 | 0.518 |
| **T** (mean of seeds 0, 1) | **0.578** | **300.1** | **0.816** | **0.950** | 0.679 |
| A1: no v1 side input | 0.535 | 277.6 | 0.813 | 0.951 | 0.659 |
| A2: 3 fixed copies | 0.557 | 289.2 | 0.803 | 0.947 | 0.664 |

- **Gate G1: PASS (2 seeds).** ΔQ +63 % (spread 0.034), ΔAUC 6v7 +0.175 (spread 0.017),
  ΔAUC 0v3 +0.109 (spread 0.001); every criterion beats its threshold by far more than 2× spread.
- **Where the gain comes from:** the convolutional reader of the raw series (A1, no v1 features:
  Q 0.535). The v1 side input adds ≈ 8 %, the per-epoch shift ≈ 4 % (A2). A2 is still trained on our
  shift model, so it does not by itself rule out learning shift-model artefacts; test_demo does that.
- **test_demo sanity, best seed (GPU seed 0; second and last look, as declared):** accuracy 0.838 vs
  0.740 (v1); AUC 0v3 0.961 vs 0.835, CI95 [+0.054, +0.205]; AUC 6v7 0.774 vs 0.646, CI95
  [+0.002, +0.25]. 0v3 confirmed; 6v7 now marginally above 0: probably real, not settled with
  50 + 50 samples. (The GPU check overwrote the CPU seed-0 JSON of the same name; the CPU numbers
  are in the table above this section and in git history, commit 831e0fb.)
- **Consequence for PLAN_ALT:** with Score ∝ Q/√t̄, a model of the teacher's quality breaks even
  with v1 at t̄ ≈ 27.8 · (0.578/0.354)² ≈ 74 µs. Latency can now be traded for quality: OB-3 becomes a
  quality-latency curve of small convolutional students (see track B's plan (internal note, not included)).
