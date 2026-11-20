# Model card: v2-v7e-distill-b5-mlp64 ("B5" = V7e distilled from a 5-seed ensemble)

- **What it is:** exactly V7e's architecture (60 summary features of the 4-channel series computed by one
  generated numba kernel, `tsclf.features.v2`, specification and hash in `config.json`; an MLP 1×64 ReLU stored as
  flat float32-exact arrays in `weights.npz`) with **different weight values**: the MLP was trained to imitate the
  averaged predictions of five independently trained copies of V7e instead of the hard labels (knowledge
  distillation). Standardisation is folded into layer 1; the prior correction (logit adjustment) and per-class
  decision biases are folded into layer 2. Experiment `20261112-alt-distill-ens`, arm B5, student seed 0.
- **Why it helps:** five MLPs trained with different seeds make partly independent errors, and averaging their
  logits raises the quality Q by ×1.038 over the single delivered V7e (on our shifted dev set), but would cost five
  MLPs per call. A single student of the same size fitted to the ensemble's soft targets keeps about half of that
  gain at zero latency cost (same kernel, same shapes; only the constants change).
- **Features:** identical to V7e (`artifacts/v2_v7e/MODEL_CARD.md`): per-channel relative scale, autocorrelation of
  ch0/ch1 at 10 lags, increment roughness and time asymmetry of ch0/ch1, 6 cross-channel correlations, sample rate,
  and statistics of the common source of ch0 and ch1 (`s01` = standardised z0 + z1): volatility clustering,
  energy dispersion in windows, phase-plane envelope and its autocorrelation, time asymmetry and third-order
  cumulants. `kernel_options` (latency only, identical decisions): `fast_fill`, `fuse_lags`, `chan_loops`,
  `fuse_more`, and since 12-nov `fast_repair` (the spike / NaN repair skips clean blocks, experiment
  `20261112-fast-repair`): bit-identical cleaning verified on arm64 (Mac M3, > 120 000 channels); on Colab's x86
  the decisions are identical (A/B: same accuracy and score in 10 runs), while the last bit of a clean channel's
  sum could round differently there (≈ 1e-16 in the features, a decision changes only at an exact tie).
- **Training:**
  - Teachers: five seeds (0-4) of V7e's recipe (`configs/alt_v7e_ref.yaml`, a copy of `configs/model_v2_v7e.yaml`:
    sklearn MLP 1×64 on the fit rows of our train split, ten copies, one clean and nine with our shift model v1 at
    noise ×0.4-1.6).
  - Student: torch MLP 60 → 64 → 8 ReLU on the same standardised features and copies, cross-entropy to the
    teachers' softmax (T = 1) of their mean logits, Adam lr 2e-3 with cosine decay to 0, batch 512, 100 epochs, no
    early stopping. Folded and rounded to float32 exactly like `train_v2.fit_mlp`.
- **Decision biases:** coordinate ascent of the expected official Score on the calibration hold-out perturbed with
  the shift model v1 (dev, seeds 101-105), as for V7e.
- **Quality (val_shifted, 20 006 rows, our shift model; paired class-stratified bootstrap vs V7e):** Q ratio
  **×1.019, CI95 [1.002, 1.038]**. That was the experiment's second look at val_shifted; with a Bonferroni 97.5 %
  interval it is [0.999, 1.041]. With the biases refitted on val_shifted itself (oracle, or 2-fold cross-fitted)
  the ratio is ×1.021, so the gain is in the ranking, not in the operating point. Recall per class
  0.801 0.993 0.902 0.843 0.960 0.964 0.696 0.679 (V7e: 0.780 0.985 0.914 0.859 0.949 0.965 0.661 0.694); pair AUC
  6v7 0.827, 0v3 0.953. `val` (no shift): ×0.999 with the delivered biases, ×1.015-1.020 with refitted biases.
  Five fresh draws of the shift model: 5 / 5 above V7e, mean ×1.016. test_demo (sanity only, n = 400): Q ×1.005,
  accuracy 0.83 (same as V7e). Expected Score change vs V7e: 0 to +2 %.
- **Latency:** the generated kernel source is V7e's (`tests/test_alt_distill.py`) except the cleaning call of
  `fast_repair`; only `if h > 0` in the hidden layer depends on the weight values (active units 0.508 → 0.535 of
  64). `fast_repair` (the cleaning was 61 % of the feature compute, and its repair walked all 256 points to fix
  ≈ 5): Colab harness A/B vs the same model without it, 5 / 5 rounds faster on both CPUs seen in Colab: **Intel
  Xeon Broadwell 2.2 GHz ×0.934** (25.6 → 23.9 µs, `experiments/colab/colab_eval_68d2413.json`) and **AMD EPYC
  7B12 ×0.894** (17.6 → 15.7 µs, `experiments/colab/colab_ab_amd_aa9e056.json`); local cold ×0.949. Official
  `colab.ipynb` on AMD EPYC 7B12 (12-nov, tag `b5fr-deliverable`): 3 runs, no failures, **15.98 µs** (the gain is
  the same-session A/B above; B5's official run, 17.65 µs, was another session whose CPU was not recorded). At
  ≈ 16 µs a run is close to the harness's 30-min wall-clock cap (estimated to bind below ≈ 15.4 µs,
  `experiments/speed_of_light.json`), so on AMD a faster kernel would gain little (≲ 2 %).
  **Lean `predict` (since 12-nov, experiment `20261112-lean-predict`):** no Python shape / dtype checks in
  `model.py`; the kernel (option `shape_guard`, passed by `model.py`) answers ABSTAIN to a wrong shape without
  reading it, and numba compilation is disabled after the warm-up (an unexpected type fails at dispatch and
  `predict` returns the fallback class). Colab harness A/B vs the previous `predict`, Intel Xeon Broadwell:
  **×0.910** (5 / 5 rounds, 23.2 → 21.1 µs, `experiments/colab/colab_eval_1942ec7.json`); identical decisions.
  Setup ≈ 4-5 s locally, ≈ 15-30 s in Colab (cap 120 s).
- **Inference dependencies:** numpy, numba (stdlib otherwise).
- **Reproducibility:** the recipe is reproducible, the bytes are not across platforms. The teachers were trained
  on a Windows laptop, and sklearn/BLAS numerics give a different MLP for the same seed on another platform (V7e's
  seed 0 trained on the Mac differs). The delivered weights give bit-identical decisions on macOS and Windows
  (0 / 20 006 val_shifted predictions differ).
- **Retrain (only on purpose: it overwrites the given folder):**
  `uv sync --all-extras --group distill` (PyTorch, training only), then
  `uv run python scripts/alt_distill.py --config configs/alt_v7e_ref.yaml --arms B5 --student-seeds 0 --export-arm B5 --export artifacts/distill_b5`
  (then copy `config.json` and `weights.npz` here and add `"fast_repair": true` to `kernel_options`, a
  latency-only option). Re-run on an Apple M3 on 2026-11-20 (teachers trained on that machine): val_shifted
  accuracy 0.864 and Q 0.571, vs 0.863 and 0.568 for the delivered weights
  (`experiments/diagnostics/20261120-distill-repro.json`). The previous model, V7e, is kept in
  `artifacts/v2_v7e`.
