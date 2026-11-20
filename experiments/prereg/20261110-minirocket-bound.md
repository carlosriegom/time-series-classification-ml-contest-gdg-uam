# 20261110-minirocket-bound — how much 6/7 and 0/3 separability do the v1 features leave on the table?

- **Date / author:** 2026-11-10, Alberto Lara García.
- **Type:** diagnostic upper bound, not a delivery candidate. Nothing in `model.py`,
  `inference/` or `artifacts/` changes; no latency is measured.
- **Question:** is the 6 vs 7 confusion (a_6 = 0.50, a_7 = 0.55 on `val_shifted` v1) and the
  0 vs 3 confusion (a_0 = 0.68, a_3 = 0.64) a property of the data, or of the 77 summary
  features of v1? A strong generic model on the raw series answers it: if it does not separate
  the pairs better, no feature engineering will.
- **Hypothesis (to be refuted):** a MiniRocket model on the raw (cleaned, normalized) series
  separates 6 vs 7 and 0 vs 3 clearly better than the v1 MLP.
- **Method, fixed now:**
  - MiniRocket (Dempster et al., 2021) implemented in numba in `src/tsclf/models/minirocket.py`
    (training only, no new dependency): the 84 length-9 kernels with weights {-1, 2},
    dilations {1, 2, 3, 4, 6, 8, 11, 16, 23, 31}, alternating padding, 2 biases per
    (kernel, dilation) from quantiles of the convolution output of random training samples,
    PPV pooling. Applied channel by channel to all 4 channels: 4 × 84 × 10 × 2 = 6 720
    features, plus 4 relative log-scales (log MAD minus its mean over channels) and
    `sample_rate`: 6 725 in total.
  - Preprocessing, shortcut-free: `_fill` of v0 (7σ despike + NaN interpolation, as v1), then
    per-sample, per-channel robust normalization `(x − median) / (1.4826·MAD)`. This removes
    `level`, the class-2/6 offset of `ch3` and every scale. Channel swaps are undone.
  - Training data: the same recipe as `configs/model_v1.yaml` on a random 30 000-row subset of
    the fit rows (seed 0): clean copy + shift v1 at 0.6× and 1.4× noise (seeds 301, 302).
  - Classifiers: ridge on standardized features (closed form via eigendecomposition of the
    Gram matrix). α chosen on the calib hold-out shifted with seed 101 (never on
    `val_shifted`). Three fits on the same features: 8 classes; 6 vs 7 only; 0 vs 3 only.
  - Reference: logits of the delivered v1 MLP (`artifacts/current`) on the same rows.
- **Primary metric:** on `val_shifted` v1 (hash `e80d63bc`), rows of the two classes of each
  pair: AUC of the pair score (MiniRocket binary specialist: decision function; v1: logit
  difference), with a paired bootstrap CI95 of ΔAUC (2 000 resamples, stratified by class).
  Also reported: best balanced accuracy of the pair, a_k and Q of the 8-class ridge (argmax),
  and the same AUCs on `val`.
- **Decision rule, per pair:**
  - ΔAUC ≥ +0.05 with CI95 > 0 → **information left**: invest in features for that pair
    (inspect which kernels/dilations carry it) or in a raw-series student.
  - ΔAUC ≤ +0.02 (or CI95 includes 0) → **near the data limit**: stop investing in that pair's
    separability; remaining gains come from latency and robust decision biases.
  - In between → report, decide with the team.
- **Translation to Score:** a_6, a_7 from 0.50/0.55 to 0.65 each multiplies their two class terms
  by ≈ (0.65/0.525)^3 ≈ 1.9, i.e. ≈ ×1.17 on the Score (geometric mean over 8 classes).
  *(Corrected in amendment 2: with the exact class term (a − λe)a², e = 1 − a, it is ×1.22;
  the a³ shortcut underestimates near the floor.)*
- **Time budget:** 45 min of compute + writing.
- **Known limits, declared before the run:**
  1. MiniRocket with ridge is one strong generic model, not the Bayes limit; a negative result
     says "not with a top-tier generic method", which is what we can afford before the 12th.
  2. 30 000 rows × 3 copies, not the whole train: a bound slightly below what the full data
     could give.
  3. `val_shifted` v1 is our own shift model; the AUC on `val` is reported as a second view.
  4. Per-channel normalization removes absolute scale. If the class lived in the ratio of
     scales between channels, the convolutions would not see it; the 4 relative log-scales
     cover that (v1 has the same information as relative log-std).

## Amendment (2026-11-10, after a 1 500-row smoke run, BEFORE the full run)
The smoke run (1 500 fit rows; its numbers are not a result) showed a design flaw, not a pair
result: class 1, which v1 gets at 0.99, came out at 0.32. Per-channel MiniRocket cannot see
cross-channel structure, which v1 has (6 Pearson correlations). A bound that lacks information
v1 has is not a bound. Changes, fixed before looking at any full-run number:
1. Raw block += 12 cross-channel Pearson correlations (6 of the normalized series, 6 of its
   first differences): 6 737 raw features.
2. A second binary specialist per pair on **[raw + the 77 v1 features]** (6 814). It answers the
   question that decides: does the raw series add anything *beyond* v1? (Its linear use of v1
   features is weaker than the MLP, so a positive ΔAUC is conservative evidence.) The 8-class
   ridge also uses raw + v1. The decision rule above applies to either specialist; the
   [raw + v1] one is the primary for the "invest" branch.
3. α grid widened to 1e-5 … 1e2 (the smoke run picked the edge of 1e-5 … 1).

## Run 1 (2026-11-10, superseded; critic: REQUEST CHANGES)
Numbers in git history (commit 4e0ee30). Kept here only as a record of what was wrong:
- 6v7 on `val_shifted`: ΔAUC [raw+v1] − v1 MLP = +0.006 [−0.015, +0.026]; 0v3: +0.055
  [+0.046, +0.064]. The "6v7 near the data limit" call was **not supported**: the reference had
  2.4× more data and a non-linear reader (critic: ridge on the v1 features alone gives 0.580 vs
  0.661 of the MLP; the v1 MLP retrained on the same 30 000 rows gives 0.627).
- Bug: the MiniRocket biases came from the first 2 000 rows of the clean copy, all of class 0
  (the train file is sorted by label).
- The `val` view kept the train-only channel swaps of classes 6 and 3 (2 249 rows), which the
  v1 features are NOT invariant to (v1 6v7 AUC on `val` 0.839 with swaps, 0.691 without). Both
  interpretation sentences built on it ("6/7 is separable without shift and the noise destroys
  it", "the 0/3 gain is robustness to noise") are withdrawn.
- Arithmetic: +5 pp on a_0 and a_3 is ×1.067 on the Score, worth ≈ +14 % of the total t̄
  (≈ 4 µs at 30.6 µs), not "≈ 1.5 µs of compute".

## Amendment 2 (2026-11-10, after critic, BEFORE run 2) — POST HOC, declared as such
Critic has already measured (scratchpad, same subset and recipe) the two same-data references
on `val_shifted`, so the comparisons below are **not blind**. Run 2 fixes the bug, makes those
numbers reproducible in the repo and is labelled **exploratory**: it can redirect effort, not
certify an improvement.
1. Biases from 2 000 rows drawn at random from the 3 stacked training copies.
2. Same-data references, all fitted on the same 30 000 × 3 rows: ridge on the 77 v1 features
   (sub-block of the same Gram) and the v1 MLP recipe of `scripts/train_v1.py` retrained on
   those rows. The delivered v1 MLP stays as a secondary reference.
3. **One primary contrast:** ΔAUC = ridge[raw + v1] − ridge[v1] (same linear reader, same
   rows): what the raw series adds to v1. Secondary: ridge[raw + v1] − v1 MLP (same rows), −
   delivered v1 MLP, and ridge[raw] − ridge[v1]. Thresholds of the decision rule unchanged,
   applied to the primary contrast; the "near the data limit" branch additionally requires the
   secondary same-data contrast not to be positive.
4. The `val` view becomes `val_noswap` (`remove_channel_swaps` applied first).
5. Score translations corrected as above.

## Result (run 2)
- Result: `experiments/diagnostics/20261110-minirocket-bound.json` (git sha 1198797, clean tree;
  not a scored run: no latency, kept out of `runs/` and the leaderboard). 355 s.
- Bias rows per class: [331, 266, 294, 237, 230, 248, 219, 175] (fixed). α inside the grid for
  every fit. The bias fix barely moves the specialists (6v7 raw+v1 0.667 → 0.668).
- AUC on the pair rows (30 000 × 3 training rows for every reader except the delivered MLP):

  | view | pair | ridge[v1] | v1 MLP same rows | v1 MLP delivered (72k) | ridge[raw] | ridge[raw+v1] |
  |---|---|---|---|---|---|---|
  | val_shifted | 6v7 | 0.580 | 0.627 | 0.661 | 0.659 | 0.668 |
  | val_shifted | 0v3 | 0.787 | 0.824 | 0.845 | 0.899 | 0.901 |
  | val_noswap | 6v7 | 0.599 | 0.658 | 0.691 | 0.680 | 0.692 |
  | val_noswap | 0v3 | 0.793 | 0.860 | 0.877 | 0.915 | 0.916 |

- ΔAUC, paired bootstrap CI95, `val_shifted`:

  | contrast | 6v7 | 0v3 |
  |---|---|---|
  | **primary:** ridge[raw+v1] − ridge[v1] | **+0.088 [+0.067, +0.109]** | **+0.114 [+0.102, +0.124]** |
  | ridge[raw+v1] − v1 MLP same rows | +0.041 [+0.019, +0.063] | +0.077 [+0.067, +0.087] |
  | ridge[raw+v1] − v1 MLP delivered | +0.006 [−0.015, +0.028] | +0.056 [+0.047, +0.065] |
  | ridge[raw] − ridge[v1] | +0.079 [+0.058, +0.102] | +0.112 [+0.100, +0.122] |

  `val_noswap` gives the same picture (6v7: +0.093 / +0.034 / +0.000; 0v3: +0.123 / +0.056 /
  +0.039).
- Best balanced accuracy of the pair on `val_shifted`, delivered v1 → ridge[raw+v1]: 6v7
  0.616 → 0.624; 0v3 0.764 → 0.825.
- **Decision, 6 vs 7 (exploratory): INFORMATION LEFT, size uncertain and probably small.** The
  relevant contrast is the same-data one: ridge[raw+v1] beats the v1 MLP retrained on the same
  30 000 × 3 rows by +0.041 [+0.019, +0.063] (one MLP seed; the CI holds evaluation-row
  variance only). So the raw series carries 6/7 information that **the v1 MLP does not extract
  from the same rows**. The primary contrast (+0.088) mostly measures the handicap of reading
  the v1 features linearly, and was chosen post hoc. Against the delivered MLP (72 000 rows,
  non-linear) a linear reader on 30 000 rows only ties (+0.006 on `val_shifted`, +0.000 on
  `val_noswap`). What we can gain against what we deliver is whatever a non-linear reader on
  [v1 + raw] with all the data adds: not measured; plausibly a few hundredths of AUC. Run 1's
  "near the data limit" is withdrawn.
- **Decision, 0 vs 3 (exploratory): INFORMATION LEFT, robust.** Every contrast is positive with
  CI > 0, including against the delivered MLP (+0.056 on `val_shifted`, +0.039 on
  `val_noswap`). For a linear reader the raw block alone does as well as raw+v1. The
  "+6 pp balanced accuracy" (0.764 → 0.825) is within the pair, at the in-sample optimal
  threshold. It does not yet reach a_k: the 8-class ridge on raw+v1 is still worse than v1 on
  a_0 (0.651 vs 0.676) and a_3 (0.616 vs 0.641). Gains in a_k need a non-linear 8-class reader.
- **Score value (exact class term (a − λe)a², e = 1 − a):** +5 pp on a_0 and a_3 → ×1.067
  Score, which pays for +14 % of t̄ (≈ 4 µs at 30.6 µs, ≈ 2.5 µs at 18 µs). +2 pp on a_6 and a_7
  (the scale "a few hundredths of AUC" suggests) → ×1.037, which pays for +7.6 % of t̄
  (≈ 2.3 µs at 30.6 µs).
- **Cost of MiniRocket columns at inference (critic micro-bench, this machine, naive 1-thread
  numba):** ≈ 0.5 µs per distinct (channel, dilation) + ≈ 0.2 µs per (kernel, bias) column
  (each column scans the L positions). k = 8 → 5.4 µs, k = 16 → 8.4, k = 32 → 13–19 per sample,
  before the Colab factor. On top of that, the median/MAD normalization costs 6.5 µs. An
  optimized kernel may be 2–4× faster; even so, k = 32 and median/MAD do not fit the ~2–4 µs
  budget. (Run 2's draft claimed the cost grows with distinct (channel, dilation) pairs, not
  with k: wrong.)
- **Next step (one experiment, both pairs, redesigned):**
  1. Micro-bench the per-column cost of an optimized PPV kernel first; that fixes the k budget
     (probably k ≤ 8 on 1–2 channels and few dilations).
  2. Use the normalization the v1 kernel already computes (mean/sd z-normalization of `buf`
     in `features_into`, free) instead of median/MAD; refit the biases with it.
  3. Select columns by greedy forward selection on the Gram blocks (or L1), not by |w| of a
     ridge on 6 814 collinear columns (the two biases of a kernel and neighbouring kernels are
     near-duplicates). Fit rows only; choose k on calib, never on `val_shifted`.
  4. Add them to the v1 features, retrain the v1 MLP on all fit rows; measure pair AUC,
     score_hat and Colab latency (A/B in `notebooks/colab_eval.ipynb`).
