# Model card: v1-mlp64

- **Features:** `src/tsclf/features/v1.py` (7-sigma despike, NaN interpolation; offset- and scale-invariant per-channel stats, ACF, cross-correlations; time-reversal asymmetry and volatility clustering of ch0/ch1; no `level`, no group).
- **Model:** MLP 1x64 ReLU (sklearn for training only), standardization folded into layer 1, logit adjustment + per-class decision biases folded into layer 2.
- **Training data:** fit rows of our train split: clean (channel swaps undone) + 2 copies perturbed with the shift model v1 at 0.6, 1.4 x its noise scale.
- **Decision biases:** coordinate ascent on the calib hold-out perturbed with the shift model v1 (5 draws).
- **Calib (shift v1 hold-out) accuracy:** 0.781.
- **Inference dependencies:** numpy, numba.
- **Retrain:** `uv run python scripts/train_v1.py --config configs/model_v1.yaml`.
