## Summary
<!-- What changes and why, in 2–4 lines. -->

## Pre-registration
- Prereg: `experiments/prereg/<id>.md` (written BEFORE running) — or "n/a (infrastructure)"
- Hypothesis:
- Success criterion: paired bootstrap CI95 of Δscore_hat on val_shifted excludes 0

## Results
<!-- From experiments/runs/<id>.json. Compare against the current best with a PAIRED bootstrap. -->
| | score_hat [CI95] | Δ vs best [paired CI95] | min a_k | min T_k | t̄ local µs (mean / p99) | t̄ Colab µs |
|---|---|---|---|---|---|---|
| this PR | | | | | | |
| best on main | | | | | | |

- Per-class a_k (val_shifted):
- test_demo (sanity only, n = 400):
- Official harness (if the predict path or the model changes):

## Review
<!-- The critic's VERDICT line and how each BLOCKER/MAJOR was handled. -->
- Verdict: APPROVE | REQUEST_CHANGES | BLOCK
- Findings addressed / justified:

## Contract checklist
- [ ] `model.py` at the root, paths relative to `__file__`, no absolute paths
- [ ] `predict` never raises and returns a native `int` in {-1, 0..7}
- [ ] Inference imports only stdlib + numpy + numba; `requirements.txt` unchanged or justified
- [ ] No `fastmath=True`; numba kernels have numpy reference + parity test
- [ ] Robustness battery passes (`pytest -m robustness`)
- [ ] Setup well under 120 s; no warmup call near 2 s
- [ ] `make test` and `make lint` pass; `make bench` before/after if inference changed
- [ ] `test_demo` not used for training, tuning or selection
- [ ] `EXPERIMENTS.md` updated (one line per experiment, negatives included)
