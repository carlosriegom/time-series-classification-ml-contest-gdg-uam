# 20261101-harness-latency-factor — in-process bench vs harness predict latency

- **Date / author:** 2026-11-01, José Carlos Riego. **Written after the measurement**, prompted by the critic's
  review of the bootstrap PR (it measured bench 1.4–1.5 µs vs harness 1.9–2.1 µs on a numba probe).
  It is recorded here for traceability, not as a pre-registration.
- **Setup (v2, after the critic's second pass):** probe `baselines/probes/numba_work/model.py` with
  PROBE_REPS ∈ {1, 20, 200}; `scripts/calibrate_harness_factor.py` runs `scripts/bench_latency.py`
  (fresh Sample per call, 5 × 20 000 calls, median of means) and the harness on `data/train_100k.npz`
  (2 runs each).
- **Result:** harness / bench ratio = 1.318 at 1.76 µs, 1.212 at 30.6 µs and 1.026 at 305 µs. The extra cost
  saturates (~0.6 µs, then ~6.5–8 µs), so neither one factor nor an affine fit works (the affine fit is
  7 % off at 300 µs). `tsclf.evaluation.harness_latency` interpolates the ratio in log(t_bench) and holds
  it constant (flagged as extrapolated) outside [1.76, 305] µs. A first single-probe estimate (1.37)
  overstated the factor for slow models.
- **Caveat:** local machine only. Repeat in Colab.
