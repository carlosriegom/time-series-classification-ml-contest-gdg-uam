---
paths:
  - "model.py"
  - "src/tsclf/inference/**"
  - "src/tsclf/features/**"
  - "src/tsclf/decision/**"
---

# Inference-path rules (loaded when these files are touched)

- Budget: every µs counts. Δln Score = −½ Δln t̄. Measure with `make bench` before and after every change.
- Only stdlib + numpy + numba. Never import training modules, pandas, sklearn, torch or wandb.
- A single `@njit` kernel per call whenever possible; at most `fastmath={"contract","arcp","reassoc"}`.
- `x.series` is read-only: never modify it in place; copy it into a preallocated buffer if you need to clean NaN.
- Handle NaN explicitly (interpolation/fill + mask) and test all-NaN, ±inf and constant inputs.
- `predict` wraps everything in try/except and returns a native `int`; fallback = the class with the largest W_k.
- Every feature function has a numpy reference twin and a parity test.
- Load artifacts only from `Path(__file__).parent`; compile and warm up in `__init__`.
