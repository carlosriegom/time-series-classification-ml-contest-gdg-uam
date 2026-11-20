# 20261112-alt-economy2 — second economy round on V7e: stop cleaning ch2/ch3, one ACF channel

- **Date / author:** 2026-11-11 23:20 (written before any arm is trained), Alberto Lara García.
  Track B, branch `exp/alt-20261112-overnight`. Nothing here touches `artifacts/current` or `model.py`.
- **Base:** V7e (delivered, `configs/model_v2_v7e.yaml`, 60 features, ten copies, kernel_options fast_fill +
  fuse_lags + chan_loops + fuse_more). Reference on THIS machine: `configs/alt_v7e_ref.yaml` (identical recipe),
  seeds 0-4, `experiments/dev/alt_v7e_ref.json`.
- **Hypothesis:** the harness latency is dominated by the code and data each call touches (20261111-v7-cold,
  20261111-v7r-economy: −20 columns gave ×0.933 in Colab). V7e still (a) cleans and z-normalises all four channels
  (`fill_fast`, the largest block of the price list, ≈ 2.2 µs local for 4 channels) although ch2/ch3 only feed
  `rel_logstd` and 5 correlations, and (b) computes the 10-lag ACF of ch0 AND ch1, two noisy views of the same
  source with the same ACF (probe tonight: acf1 0.718 vs 0.719, acf2 0.403 vs 0.404 on 24k fit rows). Dropping
  them shortens the kernel; the source statistics on `s01` may make them redundant.
- **Quick probes already run (scratch, fit rows only, not dev/val_shifted/test_demo):** ch2 as a third observation
  of the source (z2 shifted by its delay 5) makes every source statistic WORSE (env_ratio 0v3 AUC 0.900 → 0.859);
  unequal weights of z0/z1 are worse than equal weights. So the source stays `s01`; ch2/ch3 carry no source signal
  beyond their scale and correlations, which is what this experiment prices.
- **Arms (V7e recipe: ten copies, H 64, MLP seeds 0-4, features from the generated kernel with the delivered
  kernel_options; `configs/alt_econ2_<arm>.yaml` + `configs/features_alt_econ2_<arm>.json`):**
  - **A1** V7e − acf(ch1) → acf on ch0 only (50 features)
  - **A2** A1 − ddstd(ch1), trev(ch1, 3) (48)
  - **A3** no ch3: rel_logstd `ref_ch`/`ch` [0, 1, 2]; corr pairs (0,1), (0,2), (1,2) (56)
  - **A4** no ch2/ch3: rel_logstd `ref_ch` [0, 1], `ch` [0]; corr (0,1) only (52)
  - **A5** A2 ∪ A3 (44)
  - **A6** A2 ∪ A4 (40)
  - **A7** V7e with acf on `s01` instead of ch0 and ch1 (10 lags; 50)
- **Price (stored in `experiments/diagnostics/20261112-alt-economy2-price.json` BEFORE the rule is applied):**
  `scripts/cold_bench.py --pollute code`, 9 repeats, arm wrappers (seed-0 weights) interleaved with V7e
  (`model.py`). r_local = median over repeats of the per-repeat cold mean, arm / V7e. Machine: this Windows
  laptop (Intel Coffee Lake, 32 KB L1i; the code evictor runs ≈ 250 KB of distinct code, so it evicts L1i here too).
- **Statistic and screen (dev, cross-fitted biases):** net = Q × r_local^−1/2 per seed. An arm is a candidate if
  mean net > mean net(V7e) + 2·sd_net(V7e)/√5 AND its seed-0 net > V7e's seed-0 net. Best candidate by mean net.
- **Confirmation (best candidate only):** export seed 0 to `artifacts/alt/econ2_<arm>` with a wrapper in
  `baselines/alt_econ2_<arm>/model.py`; register val_shifted + test_demo once (`make eval ... FINAL=1`) against a
  V7e reference run registered on this machine (`20261112-ref-windows`). Q ratio CI95 (paired bootstrap) → Q_low.
  test_demo veto: any a_k < 0.30 or Q ratio − 1 < −10 %. Then a Colab A/B V7e vs candidate, 5 rounds, rotated
  order (needs a person): **ADOPT if mean per-round latency ratio ≤ Q_low²**.
- **Expected:** A1/A7 −0.3 to −0.5 µs local warm, cold ×0.95-0.97, ΔQ 0 to −1 %; A3/A4 drop one/two channels of
  cleaning (−0.5 to −1.1 µs local), ΔQ unknown (ch3's scale relative to ch0 depends on the source spectrum through
  the leaky integrator; class 2 is low-frequency and may need it). Expected best net +2 to +5 %.
- **Risks:** dev and val_shifted share our shift model; the cold bench ranks code footprint on THIS CPU, the Colab
  A/B decides; dropping ch2/ch3 also removes the channels where the residual train→test shift lives (shift-v1
  limit 5), which can only help on the test but is not measurable here.
- **Time budget:** ≈ 2 h + one Colab session (person, 12-nov morning).

## Result (filled after the run)
- **Dev screen (5 seeds, `experiments/dev/alt_econ2_<arm>.json`; reference `alt_v7e_ref.json`, Q 0.5518, sd 0.0031):**

| arm | F | Q (mean) | Q ratio | class that drops | cold µs (r_local) | net Q·r^−½ |
|---|---|---|---|---|---|---|
| V7e ref | 60 | 0.5518 | 1 | | 17.46 (1) | 1 |
| A1 − acf(ch1) | 50 | 0.5271 | 0.955 | a_2 0.918 → 0.867 | 17.64 (1.010) | 0.950 |
| A2 A1 − ddstd/trev(ch1) | 48 | 0.5189 | 0.940 | a_2 → 0.847 | 17.60 (1.008) | 0.937 |
| A3 no ch3 | 56 | 0.5441 | 0.986 | a_2 → 0.903 | 17.27 (0.989) | **0.991** |
| A4 no ch2/ch3 | 52 | 0.5202 | 0.943 | a_0 0.762 → 0.729, a_2, a_3 | 16.51 (0.946) | 0.970 |
| A5 A2 ∪ A3 | 44 | 0.5076 | 0.920 | | 16.59 (0.950) | 0.944 |
| A6 A2 ∪ A4 | 40 | 0.4812 | 0.872 | | 15.05 (0.862) | 0.939 |
| A7 acf on s01 | 50 | 0.5295 | 0.960 | a_2 → 0.849 | 18.40 (1.054) | 0.935 |

- **Price (`experiments/diagnostics/20261112-alt-economy2-price.json`; order, per critic: the dev Q of every arm was
  known (commit 2747c94, 23:53) BEFORE the price was measured and committed (07b8f9d, 00:25); the net rule was
  applied after that (37e8d18). The price did not depend on Q, and with every Q ratio < 1 no price could have
  passed A1/A2/A5-A7 (A4 needed r ≤ 0.88; A3 r ≤ 0.96)):** `cold_bench.py
  --pollute code`, 9 repeats, this laptop with no other job running; noisy (per-arm ranges ±2-4 µs; warm A4
  −1.78 µs, A6 −2.43 µs: the cleaning of two channels is real compute, but cold it saves less).
- **Decision: REJECT every arm** (threshold net > 1.005; best A3 0.991). Nothing to take to Colab.
- **What we learned:** the per-channel ACF of ch0 AND ch1 carries class 2 (low-frequency class): averaging two
  noisy views estimates its spectrum better, and the ACF of s01 is not a substitute (A7). ch2/ch3 scale and
  correlations carry classes 0/2/3 (A4). V7e is at its economy optimum for this feature family.
