# 20261101-official-baseline — official baseline measured with our protocol

- **Date / author:** 2026-11-01, José Carlos Riego
- **Hypothesis:** none (reference point). The official baseline (generic numpy features + sklearn
  HistGradientBoosting, contest/examples) trained on OUR train split.
- **Setup:** `scripts/train_baseline.py` (features and classifier settings imported unchanged from
  contest/examples; seed 0) → `baselines/official/model.py`. `scripts/evaluate.py` on val_shifted (= val for
  now), val and test_demo; `make bench`.
- **Expected:** val accuracy high (in-distribution); test_demo accuracy ≈ 0.41 as the organizers report;
  latency in the hundreds of µs to ms (Python features + sklearn predict per sample).
- **Use:** reference for the first real model; confirms the size of the train→test shift.
- **Caveats:** f_Colab not calibrated yet (= 1.0); val_shifted is a copy of val until the EDA.

## Result
- Run: `experiments/runs/20261101-official-baseline.json`.
- val: accuracy 0.820, min a_k 0.553 (classes 4 and 5). Bench 5.93 ms (5 repeats, sd 2.8 %); harness ratio
  1.03, extrapolated from the 305 µs probe; f_Colab = 1 (uncalibrated) → score_hat 15.85 [15.18, 16.33].
  Not submittable anyway (sklearn at inference).
- test_demo: accuracy 0.432 (matches the ≈ 0.41 the organizers report), a_k = 0.54 0.98 0.20 0.40 0.38 0.42 0.02 0.52;
  classes 2 and 6 collapse (0.99 → 0.20 and 0.97 → 0.02). Decision: reference.
