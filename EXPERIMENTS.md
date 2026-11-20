# Experiments log

One row per experiment, in the order the experiments were pre-registered: the hypothesis, the result, the
effect on latency and the decision.

- **Details:** `experiments/prereg/<id>.md` holds the hypothesis, the decision rule and the expected effect,
  written before the run, with the results and any amendments appended afterwards; `experiments/runs/<id>.json`
  is the run record (config, per-class recalls, latency, CIs); `experiments/leaderboard.md` ranks every
  registered run (`make leaderboard`). Some experiments also have files in `experiments/dev/`,
  `experiments/colab/` and `experiments/diagnostics/`.
- **Snapshot:** this public repository is a single-commit snapshot of the private development repository, so
  the `sha` fields of the run records (and the commit hashes quoted in pre-registrations and file names) refer
  to that private history. The code that drove rejected or superseded experiments was removed from the
  snapshot; their pre-registrations and run records are kept.
- **Tracks:** from 11 Nov the work was split into track A (latency, the inference kernel and the main feature
  line) and track B (alternative models: a convolutional teacher, students, distillation); ids containing
  `alt-` are track B's. `OT-n` / `OB-n` in pre-registrations are item numbers of the internal plans of track A
  / track B, which are not included. An id carries the day the experiment was planned for, so a few ids dated
  12 Nov were registered on 11 Nov.

**How to read the numbers**

- `score_hat` predicts the official Score from the per-class recalls $a_k$ on `val_shifted` (our validation
  split perturbed with a model of the test shift) and the Colab latency $\bar t$:
  $\text{Score}\approx\sqrt{60/(8\,\bar t)}\;Q$, where $Q$ is the geometric mean over classes of
  $(a_k-0.33\,e_k)\,a_k^2$ and $e_k$ is the error rate of class $k$. Δscore_hat [CI95] is a paired bootstrap;
  a change counts as an improvement only if the interval excludes 0.
- Q ×r [CI95] is the paired ratio of Q to the reference model's Q, i.e. the Score ratio at equal latency.
  **n.s.** = the interval includes 0 (differences) or 1 (ratios).
- `dev` is a selection set (calibration rows × 5 shifted copies) used to choose among variants without
  touching `val_shifted`; `test_demo` (the 400 official demo samples) is looked at once per candidate, as a
  veto only.
- A **Colab A/B** is the mean per-round ratio of the `predict` latency, candidate / reference, measured by the
  official harness in one Colab session, 3–5 rounds in rotated order (< 1 = faster). Local benches only
  screen candidates.
- Model names (in bold where introduced): v0 → v1 → E1 → M4 → V5 → V6 → V7 → V7r → V7e → B5 (delivered,
  with `fast_repair` and the lean `predict`). AUC 6v7 and 0v3 measure the separability of the two hardest
  class pairs.

| id | hypothesis | result | latency effect | decision |
|---|---|---|---|---|
| `20261101-speed-of-light` | How many samples can the harness feed a µs-fast model, and which run cap binds first? | — Local: harness overhead ≈ 40 µs per sample; the 10 M-sample cap binds below 6 µs per call (in Colab the 30-min wall-clock cap binds first, below ≈ 15 µs: `experiments/speed_of_light.json`) | — | reference |
| `20261101-official-baseline` | Reference: the official baseline (generic features + gradient boosting) on our split | score_hat 15.85 [15.18, 16.33] on `val`, latency not yet calibrated; 0.32 [0.22, 0.45] on the final `val_shifted`; `test_demo` accuracy 0.432 | 5.9 ms per call (local bench) | reference |
| `20261101-latency-ref-local` | Local half of the local → Colab latency factor (a fixed micro-benchmark suite) | — (measurement only) | — | reference |
| `20261101-harness-latency-factor` | The in-process bench underestimates the latency the harness measures | — Harness / bench ratio 1.32 at 1.8 µs, 1.21 at 31 µs, 1.03 at 305 µs | — | reference |
| `20261105-v0-mlp-features` | **v0**: shift-robust numba features + a 1×64 MLP beat the official baseline > 5× | score_hat 92.79 [57.32, 141.17] on the first `val_shifted`, ≈ 85.5 at the latency measured in Colab; not paired with the baseline | 7.0 µs local bench → 44 µs estimated in Colab (52.3 µs measured) | adopt |
| 20261110 re-registrations | v0 and the official baseline on the same `val_shifted` and machine, for a paired comparison | v0 92.24 [58.11, 140.60] vs baseline 1.35 [0.86, 2.08]: paired +90.9 [+59.2, +144.2]; baseline accuracy 0.571 (`val_shifted`), 0.432 (`test_demo`) | v0 7.07 µs local → 44.9 µs Colab (est.); baseline 5.8 ms → 22–37 ms | reference |
| `20261110-shift-v1` | A shift model fitted by fixed rules on test-like samples is a better test proxy than the hand-set v0 | Instrument change: recall error vs test-like samples 0.151 → 0.071, adversarial AUC 0.980 → 0.724 (better in 50/50 splits); v0 re-scored 92.2 → 26.6 [17.8, 38.7] | 0 | adopt |
| `20261110-decision-bias-v1` | Refitting v0's 8 per-class decision biases on a shift-v1 hold-out lifts class 6 off the score floor | +24.82 [+14.98, +41.27] (26.62 → 51.44); a_6 0.137 → 0.428, a_7 0.693 → 0.401; `test_demo` 25.7 → 49.2, n.s. (n = 400) | 0 (same kernel) | adopt |
| `20261110-features-v1` | **v1**: 77 shortcut-free features, with time-asymmetry statistics of ch0/ch1 to separate classes 4/5 | +87.44 [+55.77, +136.77] (51.44 → 138.88, Q ×2.79); a_4/a_5 0.47/0.45 → 0.93/0.92, worst class 6 at 0.496; `test_demo` +82.1 [+42.4, +147.2] | +0.5–0.65 µs local bench | adopt |
| `20261110-latency-wrapper` | A leaner `predict` path cuts the Colab harness latency without changing any prediction | Identical predictions (0 / 40 012 differ); Score ≈ ×1.28, score_hat ≈ 173 | Colab harness 50.1 → 30.6 µs (3 rotated rounds); local bench 7.47 → 7.61 µs, i.e. slower | adopt |
| `20261110-minirocket-bound` | Diagnostic: how much 0/3 and 6/7 separability do the v1 features leave? (MiniRocket + ridge, raw series) | 0v3: the raw series adds AUC +0.056 [+0.047, +0.065] over the delivered v1; 6v7: +0.006 [−0.015, +0.028], n.s. (+0.041 vs an MLP trained on the same rows) | None measured; estimated ≈ 0.5 µs per (channel, dilation) + 0.2 µs per column | exploratory |
| `20261110-latency-kernel` | A cheaper NaN/spike fill, a row-wise output layer and float32 weights cut latency, same predictions | Identical predictions (0 / 40 012); Score ≈ ×1.05, score_hat 173.0 → 181.5 | Colab harness 30.6 → 27.8 µs (3 rotated rounds); local bench 7.47 → 5.68 µs | adopt |
| `20261111-v2-economy` | **E1**: dropping the ch2/ch3 shape block (77 → 49 features) keeps Q and saves latency | +6.16 [+0.34, +12.20] with the Colab latency ratio; at equal latency −2.45 [−8.12, +3.46], n.s. Gain lost if the official generator doubled the per-sample overhead | Colab harness −9.0 % (3/3 rounds); local compute 5.47 → 4.48 µs | adopt |
| `20261111-alt-teacher` | Track B: a convolutional net on the raw series (+ v1 features) beats v1 on `dev` at equal latency | `dev` Q 0.578 vs 0.354 (+63 %, 2 seeds); AUC 0v3 0.950 vs 0.841, 6v7 0.816 vs 0.641. `test_demo` ΔAUC 0v3 [+0.054, +0.205], 6v7 [+0.002, +0.25] | Not shipped; would break even with v1 only at ≈ 74 µs | exploratory |
| `20261111-v2-minirocket` | A few MiniRocket columns on ch0/ch1 (for 0 vs 3) pay their latency | `dev` Δscore_hat vs E1: M4 +2.70, M8 +0.68, M12 +0.07 (bar 2.8): no candidate, although Q +4 to +5.4 % | +0.64 µs local for 4 columns (series length read at run time) | reject |
| `20261111-v2-minirocket-b` | **M4**: the same 4 columns, with the series length fixed at compile time, beat E1 | At equal latency +9.71 [+3.24, +16.14] (Q ×1.052). Pre-registered Δ with estimated latencies +5.87 [−0.68, +12.44], n.s.; with the Colab ratio +8.05 [+1.61, +14.46] (post hoc) | Colab A/B ×1.017 (3 rounds); confirmatory ×1.0042 (5 rounds, bar ≤ 1.032) | adopt (amended rule) |
| `20261111-alt-students` | Track B: students distilled from the teacher (MLP, or + small convolutions) beat M4 at their own latency | `dev`: none beats M4 (206.2). Best convolutional student 194.4; warm-started from M4 208.1 (+1.9, below 2× the seed spread); distillation hurt (195.6) | Colab: the first convolution op costs ≈ 2–2.5 µs fixed + ≈ 0.06–0.16 µs per filter | reject |
| `20261111-robust-bias` | Decision biases fitted for the worst 6/7 logit shift (±0.2) protect class 6 at < 1 % nominal cost | Cross-fitted `dev`: nominal +0.61 %, worst case −3.10 % (rule fails): M4's biases are already balanced between 6 and 7; the cliff is ≈ 0.27–0.35 logit away | 0 | reject |
| `20261112-integrate-students` | Adoption rules for a track-B student replacing M4 (same kernel, or convolutions + Colab A/B) | — Not run: no student passed track B's `dev` screen, so no `val_shifted` look was spent | — | reject (not run) |
| `20261111-m4-zero-latency` | Better MiniRocket biases (chosen for 0 vs 3) or another MLP recipe raise M4's Q at zero latency | `dev` Q vs control: −0.4 % (more L2), +1.2 % (longer patience; below the +1.4 % bar, exported seed identical to M4), −1.7 % (new biases). Lever F (+ `val` rows) ×1.014, n.s. | 0 (same kernel) | reject |
| `20261111-m4-r2` | Ten shift copies instead of three for M4's MLP raise Q at zero latency | `dev` Q +2.5 %; `val_shifted` Q ×1.0225 [0.9927, 1.0534], n.s.; Δscore_hat +4.44 [−1.46, +10.35], n.s.; class 6 0.510 → 0.485 | 0 (same kernel) | reject |
| `20261111-v2-extra-ops` | Cheap statistics the kernel already implements (ACF lags, increments, volatility clustering) raise M4's Q | `dev`: only the ACF of the squared series at lags 2 and 32 passes (Q +4.5 %); `val_shifted` Q ×1.034 [1.002, 1.067] | Its rule allowed only ×1.003 in Colab; not measured (local +0.2–0.6 µs) | superseded (by V5, before its A/B) |
| `20261111-v2-volclust` | **V5**: volatility clustering across scales (ACF of the squared ch0/ch1 at 11 lags, 1–64) raises Q | `val_shifted` Q ×1.161 [1.123, 1.200] vs M4; a_7 0.530 → 0.611, AUC 6v7 0.667 → 0.718. Expected Score ×1.20 vs M4 | Colab A/B ×1.021 vs the best M4 variant (bar ≤ 1.12, 5 rounds) | adopt |
| `20261111-cold-latency` | The harness times cold calls: touching less code and data per call cuts latency, same predictions | Identical predictions; Score ×1.048 at equal Q from a cheaper cleaning path (`fast_fill`); fused lag loops adopted later with V5 | Colab A/B ×0.910 for M4 + `fast_fill` vs M4 (5/5 rounds) | adopt |
| `20261111-v6-source` | **V6**: ch0 and ch1 are one source plus noise; statistics of that source (envelope, volatility) raise Q | `val_shifted` Q ×1.116 [1.083, 1.150] vs V5 (×1.296 vs M4); `test_demo` AUC 6v7 0.609 → 0.716 vs M4. Expected Score ≈ ×1.07 vs V5 | Colab A/B ×1.083 vs V5 (bar ≤ 1.1735), though the local warm bench priced it ≈ 0 | adopt |
| `20261111-v6-recipe` | Ten shift copies (or another hidden width) for V6's MLP raise Q | Ten copies: `val_shifted` Q ×1.040 [1.017, 1.065], `test_demo` Q ×0.902 (near the −10 % veto). Width 96 or 48: no gain on `dev` | 0 for ten copies (same kernel) | superseded (by V7, before delivery) |
| `20261111-v7-c3` | **V7**: third-order statistics (c3) and the envelope ACF of the source raise Q, mostly for 6 vs 7 | `val_shifted` Q ×1.149 [1.120, 1.180] vs V6; AUC 6v7 0.736 → 0.810, a_7 0.584 → 0.693. Expected Score ≈ ×1.10 vs V6 | Colab A/B ×1.081 vs V6 (bar ≤ 1.254, 5 rounds) | adopt → superseded by V7r |
| `20261111-v7-r2` | **V7r**: ten shift copies for V7's MLP raise Q at zero latency | `dev` Q +3.3 %; `val_shifted` Q ×1.023 [1.003, 1.043] (narrow pass); `test_demo` ×0.965, no veto | 0 (same kernel as V7) | adopt → superseded by V7e |
| `20261111-v7-cold` | Less generated machine code (one loop over channels, fused lag loops) speeds up cold calls | 0 / 20 006 decisions change (logits differ ≤ 2.8e-14); Score ×1.025 | Colab A/B ×0.952 for `chan_loops` + `fuse_more` (5/5 rounds); `chan_loops` alone ×1.015 | adopt |
| `20261111-v7r-economy` | **V7e**: drop 20 columns the source statistics made redundant (80 → 60 features): same Q, shorter kernel | `val_shifted` Q ×1.010 [0.990, 1.030], n.s. (same quality); expected Score ≈ ×1.045 vs V7r | Colab A/B ×0.933 vs V7r (5/5 rounds; bar ≤ 0.980) | adopt |
| `20261112-alt-distill-ens` | **B5**: distil a 5-seed ensemble of V7e's recipe into the same 60 → 64 → 8 MLP, at zero latency | Arm B5 (100 epochs): Q ×1.019 [1.002, 1.038] (Bonferroni over 2 looks: [0.999, 1.041]); Δscore_hat +6.75 [+0.76, +12.62]. Arm B3 (30 epochs) ×1.012, n.s. | 0 (identical kernel, new weights) | adopt (arm B5) |
| `20261112-alt-economy2` | Track B: a second economy round on V7e (ACF of one channel only, no cleaning of ch2/ch3) | `dev`: every arm loses Q (×0.872–0.986); best Q·latency^−½ 0.991 < 1.005. The ACF of both ch0 and ch1 carries class 2; ch2/ch3 carry 0/2/3 | Local cold bench ×0.862–1.054; no Colab A/B | reject |
| `20261112-alt-v7e-f` | Lever F on V7e: train on fit + `val` rows (+28 % rows) at zero latency | `dev` Q ×1.012 (passes), but its seed 0 (0.5570) is below the delivered V7e (0.5588): not exported | 0 (same kernel) | reject |
| `20261112-m3-probe` | Off-diagonal third-order moments of the source (`dev` Q ×1.041), fused into the c3 loop, pay their latency | — Closed at the latency gate, before any training: local cold ratio ×1.089 (×1.053 with shared products) > 1.04 | +0.27–0.31 µs warm locally (≈ +6 %) | reject |
| `20261112-distill-k10` | B5 with ten teachers and up to 300 epochs moves the student closer to the ensemble | `dev`: best student mean Q 0.5712 < 0.5728 bar; the ensemble is flat from 7 teachers (0.5830 → 0.5831); students stall at ≈ 0.571 | 0 | reject |
| `20261112-fast-repair` | Bit-identical cleaning that skips clean blocks lowers latency (the repair scanned 256 points to fix ≈ 5) | Identical decisions and logits; Score ×1.035 (Intel) / ×1.058 (AMD) | Colab A/B ×0.934 on Intel (25.6 → 23.9 µs), ×0.894 on AMD (17.6 → 15.7 µs), 5/5 rounds each | adopt |
| `20261112-lean-predict` | Moving `predict`'s Python shape/dtype checks into the numba kernel lowers latency | Identical decisions on valid inputs; Score ×1.048 on Intel; ≈ +1 % on AMD, where the 30-min wall-clock cap binds | Colab A/B ×0.910 on Intel (23.2 → 21.1 µs, 5/5 rounds); AMD 15.70 → 14.73 µs (official notebook, indicative) | adopt |
| `20261112-b5-mac`, `-b5fr-mac`, `-b5frlean-mac` | The delivered model (B5, then + `fast_repair`, + lean `predict`) registered on the reference machine | score_hat 313.78 [271.61, 365.65] → 324.65 [280.72, 376.85] → 340.37 [290.57, 392.49]; identical predictions; min a_k 0.68 | Colab 24.5 → 22.9 → 20.9 µs (scaled through the A/Bs); official notebook 14.73 µs on AMD, 3 runs, no failures | adopt (delivered) |

Run records without a row of their own: `20261111-v1-ref-windows`, `20261111-main-ref-windows` and
`20261112-ref-windows` re-register the model delivered at the time on track B's machine, so that track B
compared candidates on a single machine. `20261112-alt-distill-ens.json` records arm B3 (rejected); arm B5 was
registered as `20261112-alt-distill-b5` (track B's machine) and `20261112-b5-mac` (the reference machine).

## Where the Score came from

`score_hat` on `val_shifted` of each adopted milestone, rounded, as listed in `experiments/leaderboard.md`. The
leaderboard recomputes every run with the final latency calibration (the Colab latency measured in the
harness, or chained through same-session A/B ratios), so early values differ slightly from those recorded in
the table above. The official baseline scores below 1 on this scale.

1. **v0**, shift-robust features + a small MLP: 24
2. v0 with its per-class decision biases refitted on the shift model: 48
3. **v1**, 77 shortcut-free features: 135
4. A leaner `predict` path, then a cheaper kernel (same predictions): 173 → 181
5. **E1**, 49 features → **M4**, + 4 MiniRocket columns: 188 → 197
6. **V5**, volatility clustering at 11 lags, with a cheaper cleaning path: 237
7. **V6**, statistics of the common source of ch0 and ch1: 254
8. **V7**, third-order statistics + envelope ACF → **V7r**, ten shift copies: 281 → 287
9. **V7e**, 20 redundant columns dropped and less generated code: 308
10. **B5**, distilled from a 5-seed ensemble → + `fast_repair` → + lean `predict` (delivered): 314 → 325 → 340

These are estimates, not official scores. The official result (mean of 3 runs) was **203.9**, or **269.0** once
the organizers lifted the wall-clock cap, at 31 µs per sample and 85 % accuracy. At that latency `score_hat`
gives 279; README §7 splits the gap into latency, quality and the wall-clock cap.
