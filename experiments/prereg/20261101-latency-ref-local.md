# 20261101-latency-ref-local — reference latency suite on the local machine

- **Date / author:** 2026-11-01, José Carlos Riego
- **Purpose:** local half of the local → Colab latency factor. The same suite runs in Colab
  (notebooks/colab_eval.ipynb) and `scripts/colab_factor.py` takes the ratio per test.
- **Setup:** `make bench-suite` (20 000 calls × 5 repeats, median): empty Python call, numpy mean on (4, 256),
  numba NaN-safe mean on (4, 256), numba traversal of 100 trees of depth 6.
- **Expected:** sub-µs to a few µs per test. No hypothesis; measurement only.

## Result
- Run: `experiments/runs/20261101-latency-ref-local.json` (`experiments/latency_reference/local.json`), Apple M3:
  empty call 0.04 µs, numpy mean 2.66 µs, numba NaN-mean 1.47 µs, 100 trees 1.76 µs. Decision: reference.
