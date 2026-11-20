# 20261111-m4-zero-latency — better MiniRocket biases and MLP recipe on M4, at zero latency cost

- **Date / author:** 2026-11-11 (written before any arm is run), José Carlos Riego. PLAN_V2 OT-1 (rest) + the "suboptimal pool" note of `20261111-v2-minirocket-b`, resumed
  because the track-B students did not beat M4 on dev.
- **Hypothesis:** M4's four MiniRocket biases are quantiles of the convolution of ONE random series
  among the first 2 000 fit rows, which are all class 0 (`scripts/select_minirocket.py:99`; train is
  sorted by label). Biases chosen for the 0-vs-3 contrast they exist for, and/or a less conservative
  MLP recipe, raise Q with exactly M4's operations: same spec ops, channels, kernels, dilation,
  padding, H 64 → same generated kernel up to constants → same latency, no Colab A/B needed (as S0 in
  `20261112-integrate-students`).
- **Arms (fixed now; all with `scripts/train_v2.py`, M4's training copies, H 64, MLP seeds 0-4):**
  - **C** control: `configs/model_v2_m4.yaml` as is (same session).
  - **Ra** alpha 1e-3 (default 1e-4).
  - **Rb** max_iter 150, n_iter_no_change 10 (default 60 / 6; M4 seed 0 stopped at 52 epochs).
  - **B1** M4 spec with each MiniRocket column's bias re-chosen on fit rows only: the bias that
    maximises the univariate 0-vs-3 AUC of that column's PPV, on the clean copy of class-0 and
    class-3 fit rows, over the 5 %, 10 %, ..., 95 % quantiles of their pooled convolution values.
    Kernel, padding, dilation and channel unchanged. dev / val_shifted are never read for this.
  - **B1R** B1 with the better of Ra/Rb, run only if that R arm beat C on mean dev score_hat.
- **Selection (dev, fixed now):** the winner is the arm with the highest mean dev score_hat over the 5
  seeds; it is a candidate only if it beats C (same run) by ≥ 2 × sd(C)/√5. Otherwise "no gain".
- **Confirmation (candidate, seed 0 exported to `artifacts/v2_m4z`):** register on val_shifted +
  test_demo once (`evaluate.py --final --register 20261111-m4-zero-latency`, Mac M3, hash e80d63bc);
  **ADOPT if the CI95 of Q_cand/Q_M4 vs `20261111-v2-minirocket-b` lies above 1** (paired, class-
  stratified bootstrap, `scripts/student_gate.py`'s `q_ratio_ci`), and the test_demo veto does not
  fire (any a_k < 0.30, or Q ratio − 1 < −10 %). Same kernel → no Colab A/B; `make bench` reported.
- **Also prepared (not evaluable, PLAN_V2 lever F, team decision 12-nov 09:00):** the final arm
  (candidate if adopted, else M4) retrained on fit rows + `val` rows (`--extra-val`), exported to
  `artifacts/v2_f`. dev (calib rows of train, disjoint from val) still reports it as a sanity check;
  val_shifted cannot (it is derived from val).
- **Expected:** B1 +0 to +3 % Q (0/3 classes); Ra/Rb ±1 %. Seed sd of dev score_hat ≈ 1-2 %.
- **Limits:** dev was used for every earlier v2 selection (mild selection bias); val_shifted is the
  held-out confirmation; a retrained MLP moves many predictions, so only gains ≳ 3 % in Q can pass.
- **Time budget:** ≈ 1.5 h.

### Amendment 1 (before B1 was run; C/Ra/Rb already running, B1 not)
- B1's bias search uses the three training copies of M4 (clean, noise 0.6×, noise 1.4×) of the class-0
  and class-3 fit rows, pooled, instead of the clean copy only: the MLP trains on those copies, and a
  bias picked on clean series could be fragile to the test noise. Everything else unchanged.

### Amendment 2 (after the dev results, before any val_shifted / test_demo look; critic review)
- **The deviation changes the verdict.** By the pre-registered statistic (each arm's dev score_hat), Rb is a
  candidate: 200.15 vs threshold 197.30 + 2 × 3.00/√5 = 199.98; by Q it is not (0.3764 vs 0.3771). Part of
  Rb's margin is its lower measured latency (26.52 vs 26.66 µs, load noise; same kernel). The
  pre-registered confirmation therefore runs for **Rb seed 0** exactly as written (export to
  `artifacts/v2_m4z`, val_shifted + test_demo once, Q-ratio CI95 > 1 vs `20261111-v2-minirocket-b`, veto).
- **Lever F gets an independent pre-registered check** (val_shifted cannot judge it): test_demo once for
  `artifacts/v2_f` (seed 0) with the same veto (any a_k < 0.30, or Q ratio vs M4 − 1 < −10 %) → if it fires,
  F is not proposed. If the team adopts F on 12-nov: the official `colab.ipynb` with v2_f in
  `artifacts/current` before sending (same kernel, so no latency A/B).

## Result (filled after the run)
- Dev results: `experiments/dev/model_v2_m4z_{c,ra,rb,b1,b1r}.json`, bias search
  `experiments/dev/features_v2_m4b1_biases.json`, logs not kept (same numbers in the JSONs).
- **Decision: NO GAIN — M4 stays.** By Q no arm beats C by 2 × sd(C)/√5 (≈ +1.4 %); by the pre-registered
  score_hat Rb does (see amendment 2) and its pre-registered confirmation rejects it (below).

| dev, 5 seeds (0-4) | Q mean | Q vs C | seed-0 Q | note |
|---|---|---|---|---|
| C (M4 recipe) | 0.3720 | — | 0.3789 | seed sd 0.0055 |
| Ra alpha 1e-3 | 0.3704 | −0.4 % | 0.3680 | |
| Rb max_iter 150 / patience 10 | 0.3764 | +1.2 % | 0.3789 | below threshold; gains from seeds that stopped early in C |
| B1 biases re-chosen for 0v3 | 0.3656 | −1.7 % | 0.3673 | AUC 0v3 0.865 vs 0.872 |
| B1R B1 + Rb | 0.3688 | −0.9 % | 0.3685 | run because Rb beat C (rule) |

- **B1 does not help (−1.7 % of Q, 0v3 AUC 0.865 vs 0.872); mechanism not tested.** The per-column
  univariate AUC gain (0.00-0.03) is the maximum over 19 quantiles on 2 000 rows per class, biased upwards by
  about that much; or the four columns, selected jointly with their biases, lose complementarity. The
  "class-0 pool" of M4's biases is not worth fixing at this point.
- **Rb:** longer patience removes the early stops of some seeds (C seed 1 stopped at 27 epochs) and lowers
  the seed variance; the exported seed 0 is identical in quality (Q 0.3789 both). Not adopted.
- **Deviation (corrected in amendment 2):** ranking by Q (= dev score_hat at a common latency) instead of
  each arm's score_hat, because every arm has the same kernel and the per-arm prices were measured while
  other arms trained in parallel (26.33-26.66 µs, load noise). **It changes the verdict for Rb** (candidate
  by score_hat 200.15 > 199.98, not by Q 0.3764 < 0.3771), so Rb got the pre-registered confirmation.
- **Rb confirmation (pre-registered): REJECT.** Rb seed 0 exported to `artifacts/v2_m4z` has weights
  **byte-identical to M4** (and the same decision biases): with `early_stopping` sklearn restores the best
  validation coefficients, and the extra patience found no better epoch. Q ratio vs M4 = 1 exactly, CI95
  [1, 1] → not above 1. Not registered (same predictions as M4); the export was discarded.
- **Design limit for future pre-registrations:** selection on the mean of 5 seeds, export of seed 0 — the
  winner's mean can come from other seeds (here Rb's).
- **Lever F (prepared for the 12-nov 09:00 team decision):** `artifacts/v2_f` = M4 recipe trained on fit
  rows + val rows (`train_v2.py --extra-val`, 276 003 training rows vs 215 985), same specification and
  kernel as M4 (byte-identical spec; no A/B needed). dev is disjoint from val, so it can compare F with C
  per seed: Q ratio F/C 1.009, 1.007, 0.991, 1.035, 1.027 (mean ×1.014). Seed pairing pairs nothing here
  (different data → different trajectories): unpaired (Welch) t ≈ 1.4; against Rb's mean (no early stops)
  F is +0.2 %; the exported seed 0 is ×1.009, inside the seed sd (≈ 1.5 %). val_shifted cannot judge F.
- **Lever F, test_demo once (amendment 2): no veto.** a_k M4 0.62 1.00 0.96 0.78 0.90 0.90 0.48 0.44 →
  F 0.56 0.96 1.00 0.72 0.94 0.90 0.48 0.58; accuracy 0.760 → 0.768 (51/400 predictions change); Q ratio
  ×1.076, CI95 [0.87, 1.39] (n = 400: uninformative about a gain).
- **Reading of F: no detectable harm, no demonstrable gain** (prior expectation of lever F: ×1.00-1.02).
  Decision belongs to the team (12-nov 09:00). Artifact `artifacts/v2_f` (wrapper `baselines/v2_f_ref`),
  config `configs/model_v2_m4z_f.yaml` run with `--extra-val`; MODEL_CARD notes its class-1 decision bias
  (−1.31 vs ±0.34 in M4; flat on dev). `scripts/train_v2.py` without `--extra-val` reproduces M4's
  weights.npz byte for byte (config.json now also records `train_extra_val` and `train_rows`).
