# 20261111-cold-latency — the harness times cold calls; a smaller footprint of M4's predict is faster there

- **Date / author:** 11-nov-2026, José Carlos Riego
- **Hypothesis:** the official harness runs `predict` in a worker that blocks on a Pipe `recv()`
  between samples (~400 µs of harness work per sample in Colab), so every timed call starts with
  cold caches / TLB / branch predictors. M4 pays ≈ 9 µs more over its in-process Colab bench than a
  tiny numba probe does (25.4 vs 9.9 µs; the probe's fixed gap is 6–7 µs). Reducing what one call
  touches (machine code, weights, work buffers, Python wrapper work) lowers the harness latency
  without changing predictions.
- **Mechanism:** a cold call pays one miss per cache line / page it touches for the first time.
  M4 touches ≈ 14 KB of float32 W1, 2 KB of W2, 8 KB of float64 z-scores, 2 KB of padded z, the
  4 KB input and the machine code of a generated kernel (tens of KB) plus the numba dispatcher and
  the Python wrapper. Fewer bytes / lines / pages → fewer cold misses.
- **Instrument:**
  1. `scripts/cold_bench.py`: in-process warm vs cold latency (cold = untimed pollution before each
     call: a data sweep larger than the caches and/or interpreted Python work; the `Sample` is built
     from bytes after the pollution, like the harness). Models interleaved in rotated order, R ≥ 5
     repeats, median and spread of per-repeat means; shared machine → never compare non-interleaved
     numbers.
  2. Decomposition of M4's cold penalty: (a) numba dispatcher with M4's signature returning 0,
     (b) + reading the frozen weights, (c) + the work buffers, (d) cumulative prefixes of the
     generated feature kernel (cleaning, z-norm, each op), (e) full kernel; machine-code size per
     compiled signature.
  3. Optional: the official harness locally (`--source file:data/val.npz --runs 1
     --set time_budget_s=5`) to see whether it reproduces the gap.
- **Variants (behind options; defaults keep today's `model.py` + `artifacts/current` byte-identical):**
  float32 work buffers; int8 / float16-stored weights dequantised on the fly; compacted generated
  code (fused ACF lags, fused passes over the series); cheaper cleaning path; leaner Python wrapper.
  Each variant reports the number of changed `val_shifted` predictions vs M4 (0 is the goal).
- **Expected Δlatency:** −3 to −8 µs in the Colab harness (25.4 µs → 17–22 µs), i.e. +7 % to
  +22 % of Score at equal Q (Δln Score = −½ Δln t̄). Local cold bench is only a screen.
- **Decision rule (Colab is the judge):** Colab A/B of the harness on `val` in ONE session,
  5 rounds with rotated order, `AB_MODELS = ["model.py", <variants>]`. Adopt a variant if
  - its predictions on `val_shifted` are identical to M4 and its mean per-round latency ratio vs
    M4 (same round) is < 1; or
  - its predictions change and the mean latency ratio is ≤ (Q_low)², where Q_low is the lower end of
    the paired, class-stratified bootstrap CI95 of Q_variant / Q_M4 on `val_shifted`
    (`scripts/student_gate.py` `q_ratio_ci`, reference run 20261111-v2-minirocket-b).
  Local cold numbers decide only which variants go to Colab.
- **Time budget:** ≈ 2.5 h (instrument + decomposition + variants), one Colab session ≈ 20 min.

## Result (filled after the run)
- Run: `experiments/runs/20261111-cold-latency.json` (after the Colab A/B)
- Decision: ADOPT | REJECT | ITERATE — reason

## Result (Colab A/B `experiments/colab/colab_eval_769606c.json`, run with the V5 arms of 20261111-v2-volclust)
- M4+fast_fill / M4 per round: 0.902, 0.879, 0.926, 0.917, 0.925 → **mean 0.910 < 1, 5 / 5 rounds, identical
  predictions → ADOPT fast_fill** (≈ −9 % harness latency, Score ×1.048). compact and compact_int16 were not
  in this session (their local cold numbers did not beat fast_fill on M4); fuse_lags is adopted together with
  V5 (V5 compact faster than V5+fast_fill in 5 / 5 rounds).
